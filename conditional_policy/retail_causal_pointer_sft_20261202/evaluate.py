"""Evaluate conditional field generation on causal expert prefixes, using only validation to calibrate gates."""
import numpy as np
import torch


def _digits(keys):
    return keys[..., 0, None] // (12 ** np.arange(11, dtype=np.int64)) % 12


def _summarize(action, target, signal, prediction):
    """Denominator of strict is every expert TRADE, including ones the gate misses."""
    true_order = _digits(target)
    pred_order = _digits(prediction)
    true_count = (true_order > 0).sum(-1)
    pred_count = (pred_order > 0).sum(-1)
    # Each nonzero digit is one distinct symbol in 1..11; digit 11 is cash.
    true_set = np.where(true_order > 0, 1 << true_order, 0).sum(-1)
    pred_set = np.where(pred_order > 0, 1 << pred_order, 0).sum(-1)
    support_ok = true_set == pred_set
    order_ok = target[..., 0] == prediction[..., 0]
    exact = np.all(target == prediction, axis=-1)
    tp = action & signal
    hit = tp & exact
    trades = int(signal.sum())
    expert = int(action.sum())
    def rate(num, den):
        return float(num / den) if den else None
    sizes = []
    for component_group in (1, 2, 3):
        group = action & (np.minimum(true_count, 3) == component_group)
        detected = group & signal
        sizes.append(dict(n=int(group.sum()), trig=int(detected.sum()),
                          count=int((detected & (true_count == pred_count)).sum()),
                          support=int((detected & support_ok).sum()),
                          ordered=int((detected & order_ok).sum()), hits=int((group & hit).sum()),
                          strict=rate((group & hit).sum(), group.sum())))
    return dict(points=int(action.size), expert=expert, trades=trades, tp=int(tp.sum()),
                hits=int(hit.sum()), strict=rate(hit.sum(), expert), recall=rate(tp.sum(), expert),
                precision=rate(tp.sum(), trades), overall_exact=rate((hit | (~action & ~signal)).sum(), action.size),
                multi_rate=rate((signal & (pred_count>=2)).sum(), trades),
                predicted_components=[int((signal & (pred_count.clip(max=3)==n)).sum()) for n in (1,2,3)],
                cash_only=int((signal & (prediction[...,0]==11)).sum()), sizes=sizes,
                first_failure=dict(gate=int((action & ~signal).sum()),
                                   count=int((tp & (true_count != pred_count)).sum()),
                                   support=int((tp & (true_count == pred_count) & ~support_ok).sum()),
                                   order=int((tp & support_ok & ~order_ok).sum()),
                                   shape=int((tp & order_ok & ~exact).sum())))


@torch.inference_mode()
def predict(model, data, batch_size=32, with_oracle=False):
    model.eval()
    scores, keys, oracle = [], [], []
    for idx in torch.arange(len(data), device=data.a.device).split(batch_size):
        batch = data.batch(idx)
        e,c = model.sequence(*batch)
        anchor = model.anchor_history(batch[3]) if model.edit else None
        g,k = model.selection(e,c,anchor)
        scores.append(g.float().cpu().numpy())
        keys.append(k.long().cpu().numpy())
        if with_oracle:
            trade = batch[2].bool()
            if not trade.any():
                continue
            y = batch[3][trade]
            if hasattr(model, "predict_given_order"):
                forced = model.predict_given_order(e[trade], c[trade], y)
            else:
                from native_decoder import native_rank
                order,count,_ = model.fields(y)
                ref = None if anchor is None else anchor[trade]
                fields = model.raw(e[trade], c[trade], force_count=count, anchor=ref,
                                   force_rank=native_rank(order,count))
                forced = model.to_key(*fields)
            if not torch.equal(forced[:,0], y[:,0]):
                raise ValueError("Oracle decode changed the forced target support or order")
            oracle.append(forced.long().cpu().numpy())
    gate, predicted = np.concatenate(scores), np.concatenate(keys)
    if not np.isfinite(gate).all():
        raise ValueError("non-finite gate scores")
    return gate, predicted, np.concatenate(oracle) if oracle else None


def validation_dates(account_days):
    dates = np.random.default_rng(417).permutation(np.unique(account_days))
    cal = np.isin(account_days, dates[::2])
    if np.all(cal) or not np.any(cal):
        raise ValueError("two or more validation dates required")
    return cal


def _by_day(days, action, target, signal, predicted):
    hit = action & signal & np.all(target==predicted, axis=-1)
    out = {}
    for day in np.unique(days):
        selected = days == day
        out[str(day)] = dict(expert=int(action[selected].sum()), hits=int(hit[selected].sum()),
                             tp=int((action[selected]&signal[selected]).sum()),
                             signals=int(signal[selected].sum()), points=int(action[selected].size))
    return out


def validate(model, data, batch_size=32):
    gate, pred, _ = predict(model, data, batch_size)
    a = data.a.cpu().numpy().astype(bool)
    y = data.y.cpu().numpy()
    days = np.asarray(data.account_days)
    cal = validation_dates(days)
    target_trade_rate = float(a[cal].mean())
    threshold = float(np.quantile(gate[cal], 1-target_trade_rate, method="higher"))
    signal = gate>=threshold
    return dict(threshold=threshold, calibration_target_rate=target_trade_rate,
                calibration=_summarize(a[cal], y[cal], signal[cal], pred[cal]),
                confirmation=_summarize(a[~cal],y[~cal],signal[~cal],pred[~cal]),
                full_validation=_summarize(a,y,signal,pred),
                confirmation_by_day=_by_day(days[~cal],a[~cal],y[~cal],signal[~cal],pred[~cal]))


def _tv_stats(predicted, actual):
    if not len(predicted):
        return dict(n=0,mean=None,median=None,within_5pp=None)
    from networks import decode_keys
    unique, inv = np.unique(predicted, axis=0, return_inverse=True)
    decoded = decode_keys(unique)[inv]
    if not np.isfinite(decoded).all() or not np.allclose(decoded.sum(1),1,atol=2e-6):
        raise ValueError("Invalid generated portfolio")
    tv = .5*np.abs(decoded-actual).sum(1)
    return dict(n=len(tv),mean=float(tv.mean()),median=float(np.median(tv)),within_5pp=float((tv<=.05).mean()))


def test_eval(model, data, threshold, batch_size=32):
    """Freeze epoch and validation threshold before evaluating the held-out split."""
    gate,pred,oracle = predict(model,data,batch_size,with_oracle=True)
    action = data.a.cpu().numpy().astype(bool)
    y = data.y.cpu().numpy()
    signal = gate>=threshold
    out = _summarize(action,y,signal,pred)
    out["threshold"] = float(threshold)
    out["by_day"] = _by_day(data.account_days, action, y, signal, pred)
    target = data.target.cpu().numpy()
    both = action & signal
    out["tv_both_trade"] = _tv_stats(pred[both], target[both])
    buckets = (_digits(y[action])>0).sum(1).clip(max=3)
    out["true_order_shape"] = []
    for n in (1,2,3):
        mask = buckets==n
        forced = oracle[mask] if oracle is not None else np.zeros((0,3),np.int64)
        hits = int(np.all(forced==y[action][mask],axis=1).sum())
        out["true_order_shape"].append(dict(n=int(mask.sum()),hits=hits,
            tv=_tv_stats(forced,target[action][mask])))
    return out


def paired_date_bootstrap(a, b, draws=5000, seed=417):
    """Strict accuracy A minus B; resample whole dates, retain each date's expert denominator."""
    dates=sorted(a)
    if not dates or draws<1 or dates!=sorted(b):
        raise ValueError("matched nonempty date sets and positive draws required")
    exp=np.array([a[d]["expert"] for d in dates],dtype=np.int64)
    if not np.array_equal(exp,[b[d]["expert"] for d in dates]) or exp.sum()==0:
        raise ValueError("unmatched expert TRADE denominators")
    diff=np.array([a[d]["hits"]-b[d]["hits"] for d in dates],dtype=np.int64)
    ids=np.random.default_rng(seed).integers(len(dates),size=(draws,len(dates)))
    totals=exp[ids].sum(1)
    valid=totals>0
    samples=diff[ids].sum(1)[valid]/totals[valid]
    return dict(delta=float(diff.sum()/exp.sum()),lo=float(np.quantile(samples,.025)),
                hi=float(np.quantile(samples,.975)),dates=len(dates),draws=int(valid.sum()),seed=seed)
