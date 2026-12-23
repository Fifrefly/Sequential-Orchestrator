"""Exact, dependency-free proposal checks. Python 3.10+; run python -m orchestrator.routing.check."""
from itertools import product, permutations
from math import isclose


def check(m=.75, h=.20, prior=.5, r=1., eta=0., mix=0.):
    """Enumerate (Y,Z,received diagnosis, expert A, expert B) and every 2-call policy."""
    q = r*(1-eta)+(1-r)*eta
    joint = []
    for y,z,d,a,b in product(range(2), repeat=5):
        pa = m + (h if z == 0 else -h)
        pb = 2*m-pa
        # P(both correct) under independent or common-uniform draws.
        both = (1-mix)*pa*pb + mix*min(pa,pb)
        pe = {(True,True):both, (True,False):pa-both,
              (False,True):pb-both, (False,False):1-pa-pb+both}[a==y,b==y]
        w = .5*(prior if z==0 else 1-prior)*(q if d==z else 1-q)*pe
        joint.append((y,(d,a,b),w))
    assert isclose(sum(w for _,_,w in joint),1.)

    def stop(rows):
        return max(sum(w for y,_,w in rows if y==guess) for guess in (0,1))

    def value(rows, available, horizon, fixed=(), greedy=False):
        # Keep unnormalised masses so child values sum to parent accuracy.
        best = stop(rows)
        if not horizon or not rows:
            return best
        def split(i):
            return [[row for row in rows if row[1][i]==o] for o in (0,1)]
        choices = fixed[:1] or available
        if greedy:
            i = max(choices, key=lambda k: sum(map(stop,split(k))))
            if sum(map(stop,split(i))) <= best + 1e-12:
                return best
            choices = (i,)
        for i in choices:
            left = tuple(k for k in available if k!=i)
            branch = sum(value(group,left,horizon-1,fixed[1:],greedy) for group in split(i))
            best = max(best,branch)
        return best

    actions = (0,1,2)
    pair = value(joint,actions,2,(1,2))
    fixed = max(value(joint,actions,2,order) for order in permutations(actions,2))
    greedy = value(joint,actions,2,greedy=True)
    opt = value(joint,actions,2)
    p = max(prior,1-prior)
    for got, expected in [(pair,m+h*(2*p-1)),(fixed,pair),(greedy,pair),
                          (opt,m+h*(2*max(p,q)-1))]:
        assert isclose(got,expected,abs_tol=1e-12), (got,expected)
    return q, pair, fixed, greedy, opt


def upper_bound(h, mix, m=.75, tpr=.85, fpr=.30):
    """Grant Z and both expert outputs, then choose which one to verify."""
    total = 0.
    for z,a,b in product((0,1), repeat=3):
        pa,pb = (m+h,m-h) if z==0 else (m-h,m+h)
        j = (1-mix)*pa*pb + mix*min(pa,pb)
        def weight(y):
            # Joint mass of y,z,a,b for uniform independent y,z
            return .25*{(True,True):j,(True,False):pa-j,
                        (False,True):pb-j,(False,False):1-pa-pb+j}[a==y,b==y]
        def verify(x):
            yes = [weight(y)*(tpr if x==y else fpr) for y in (0,1)]
            no = [weight(y)-yes[y] for y in (0,1)]
            return max(yes)+max(no)
        total += max(verify(a),verify(b))
    return total


if __name__ == "__main__":
    print("p(A)    r   eta     q    A+B   fixed greedy optimal")
    for prior,r,eta in [(0.5,1,0),(0.5,1,.125),(0.5,1,.25),(.5,1,.5),(.8,.9,.15),(.5,.9,.15)]:
        print(" ".join(f"{x:6.3f}" for x in (prior,r,eta,*check(prior=prior,r=r,eta=eta))))
    cases = list(product((.0,.05,.10,.2),(.1,.3,.5,.6,.8,.95),(.5,.8,.95,1.),
                         (0.,.05,.125,.25,.5),(0.,.5,1.)))
    for h,p,r,e,g in cases:
        check(h=h,prior=p,r=r,eta=e,mix=g)
    print(f"Passed {len(cases)} parameter combinations.")

    print("Upper bound for h=0.10, granted type and both answers:")
    for g,expected in [(0.,.873625),(.5,.85),(1.,.8575)]:
        cap = upper_bound(.1,g)
        assert isclose(cap,expected,abs_tol=1e-12)
        print(f"g={g:.1f}   upper={cap:.6f}")
