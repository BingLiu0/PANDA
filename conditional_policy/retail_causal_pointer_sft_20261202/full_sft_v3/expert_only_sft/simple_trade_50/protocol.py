"""Frozen joint acceptance standard for the 50-epoch campaign."""
EPOCHS=50
STEPS=313
UPDATES=EPOCHS*STEPS
ACTION_TARGET=.90
SIMPLE_TARGET=.50

def grade(m):
    a=m['accuracy'];s=m['simple_exact']
    passed=a>=ACTION_TARGET and s>=SIMPLE_TARGET
    # When all candidates miss, minimize the sum of shortfalls in percentage points.
    return (passed,-max(0.,ACTION_TARGET-a)-max(0.,SIMPLE_TARGET-s),s,a)
