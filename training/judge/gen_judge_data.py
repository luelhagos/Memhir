"""Synthetic step-by-step solutions with planted mistakes, for training a judge.

Each sample is a student's written work on one problem (sometimes two problems
on the same page): the lines a camera would read, as plain keyboard text, and
the verdict the tutor should give for every line, using the app's contract
(verdict correct / error / consistent, the mistake category, a reason, two
hints that never give the answer, a one-sentence summary).

Traces come from rule-based solvers (linear, brackets, two-sided, fractions,
quadratics, 2x2 systems, derivatives, integrals). A mistake is planted at a
random step by a rule that knows its own category; the solver then carries on
from the wrong line, so the lines after it are "consistent", exactly as the app
defines it. SymPy checks every correct step (same solution set as the line
above) and every planted error (a different one); a plant that happens to be
harmless is thrown away and redrawn.

    python gen_judge_data.py --n 20000 --out data/judge_train.jsonl --seed 1
    python gen_judge_data.py --n 1000  --out data/judge_test.jsonl  --seed 2
    python gen_judge_data.py --show 5                       # print a few samples
"""

import argparse
import json
import random
import re
from fractions import Fraction
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
x, y = sp.symbols("x y")

MISTAKES = ["sign", "arithmetic", "distribution", "dropped term", "one side only", "exponent", "fraction", "copying"]

# ------------------------------------------------------------------ text


def fmt(expr) -> str:
    """SymPy -> the plain keyboard text the reader produces: 2x + 6, x^2 - 3x, x/4, 2(x + 3)."""
    s = sp.sstr(expr, order="lex")
    s = s.replace("**", "^")
    s = re.sub(r"(?<![\w)])(\d+)\*([a-zA-Z(])", r"\1\2", s)   # 2*x -> 2x, 3*(x+1) -> 3(x+1)
    s = re.sub(r"(?<![\w)])-(\d+)\*([a-zA-Z(])", r"-\1\2", s)
    s = s.replace("*", " * ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def eq_text(lhs, rhs) -> str:
    return f"{fmt(lhs)} = {fmt(rhs)}"


def num(n) -> str:
    return fmt(sp.nsimplify(n))


def signed(n) -> str:
    """'+ 6' or '- 6' for writing a term being moved."""
    n = sp.nsimplify(n)
    return ("- " if n < 0 else "+ ") + fmt(abs(n))


# ------------------------------------------------------------------ solvers
# A solver takes an equation state (lhs, rhs) and returns the next state plus a
# description of the operation (used by the mistake rules and the hints).


def expand_step(lhs, rhs):
    el, er = sp.expand(lhs), sp.expand(rhs)
    if el == lhs and er == rhs:
        return None
    return (el, er), {"op": "expand"}


def move_constant_step(lhs, rhs):
    c = lhs.as_independent(x, as_Add=True)[0]
    if c == 0:
        return None
    return (sp.expand(lhs - c), sp.expand(rhs - c)), {"op": "move", "term": c, "side": "left"}


def move_x_step(lhs, rhs):
    xs = rhs.as_independent(x, as_Add=True)[1]
    if xs == 0:
        return None
    return (sp.expand(lhs - xs), sp.expand(rhs - xs)), {"op": "move", "term": xs, "side": "right"}


def divide_step(lhs, rhs):
    if lhs == x:
        return None
    a = lhs.coeff(x)
    if a == 0 or lhs != a * x:
        return None
    return (x, sp.nsimplify(rhs / a)), {"op": "divide", "by": a}


LINEAR_STEPS = [expand_step, move_constant_step, move_x_step, divide_step]


def solve_linear(lhs, rhs):
    """The correct chain of states after (lhs, rhs), with the operation that made each."""
    states, ops = [], []
    while True:
        for step in LINEAR_STEPS:
            r = step(lhs, rhs)
            if r:
                (lhs, rhs), op = r
                states.append((lhs, rhs))
                ops.append(op)
                break
        else:
            return states, ops


# ------------------------------------------------------------------ problem families


def rnd_nonzero(rng, lo, hi):
    while True:
        v = rng.randint(lo, hi)
        if v != 0:
            return v


def family_linear(rng):
    a, b = rnd_nonzero(rng, -9, 9), rnd_nonzero(rng, -12, 12)
    sol = rng.randint(-8, 8)
    return ("Solve for x", (a * x + b, sp.Integer(a * sol + b)))


def family_bracket(rng):
    a, b = rnd_nonzero(rng, -6, 6), rnd_nonzero(rng, -9, 9)
    sol = rng.randint(-6, 6)
    lhs = sp.Mul(sp.Integer(a), x + b, evaluate=False)   # keep the bracket; SymPy would distribute it
    return ("Solve for x", (lhs, sp.Integer(a * (sol + b))))


def family_two_sided(rng):
    a, c = rnd_nonzero(rng, -7, 7), rnd_nonzero(rng, -7, 7)
    while c == a:
        c = rnd_nonzero(rng, -7, 7)
    b, sol = rng.randint(-9, 9), rng.randint(-6, 6)
    d = a * sol + b - c * sol
    return ("Solve for x", (a * x + b, c * x + d))


def family_fraction(rng):
    a, b = rng.randint(2, 6), rnd_nonzero(rng, -7, 7)
    sol = a * rng.randint(-4, 4)
    return ("Solve for x", (x / a + b, sp.Integer(sol // a + b)))


# ------------------------------------------------------------------ building a trace


def linear_trace(rng, family):
    """A solved linear-type problem with a mistake planted (or not)."""
    title, (lhs, rhs) = family(rng)
    states = [(lhs, rhs)]
    nxt, ops = solve_linear(lhs, rhs)
    states += nxt
    ops = [{"op": "given"}] + ops
    if len(states) < 3:
        return None
    lines = [eq_text(l, r) for l, r in states]
    return {"title": title, "states": states, "ops": ops, "lines": lines, "kind": "linear"}


def plant_linear(rng, trace):
    """Replace one step by a wrong version of itself and re-solve from there.
    Returns (lines, verdicts, mistakes, error index, hint, hint2, reason) or None."""
    states, ops = trace["states"], trace["ops"]
    candidates = [i for i in range(1, len(states))]
    rng.shuffle(candidates)
    for i in candidates:
        prev_l, prev_r = states[i - 1]
        op = ops[i]
        good_l, good_r = states[i]
        choices = []
        if op["op"] == "move":
            t = op["term"]
            if op["side"] == "left":
                choices.append(("sign", (sp.expand(prev_l - t), sp.expand(prev_r + t)),
                                f"Moving {fmt(t)} across the equals sign should change its sign.",
                                f"Check the sign of {fmt(abs(t)) if t.is_number else fmt(t)} when it crosses the equals sign.",
                                f"When {fmt(abs(t)) if t.is_number else fmt(t)} moves to the other side, what happens to its sign?"))
                choices.append(("one side only", (sp.expand(prev_l - t), prev_r),
                                f"{fmt(t)} was removed from the left side only.",
                                "Whatever you do to one side, do to the other side too.",
                                f"You took {fmt(t)} away on the left; the right side needs the same."))
                if t.is_number:
                    wrong = prev_r - t + rng.choice([-2, -1, 1, 2, 10])
                    choices.append(("arithmetic", (sp.expand(prev_l - t), sp.expand(wrong)),
                                    f"{fmt(prev_r)} {signed(-t)} does not give {fmt(wrong)}.",
                                    "Recheck the arithmetic on the right-hand side.",
                                    f"Work out {fmt(prev_r)} {signed(-t)} again, slowly."))
            else:
                choices.append(("sign", (sp.expand(prev_l + t), sp.expand(prev_r - t)),
                                f"Moving {fmt(t)} across the equals sign should change its sign.",
                                f"Check the sign of {fmt(t)} when it crosses the equals sign.",
                                f"When {fmt(t)} moves to the other side, what happens to its sign?"))
                choices.append(("dropped term", (prev_l, sp.expand(prev_r - t)),
                                f"The {fmt(t)} term disappeared instead of moving to the left.",
                                "A term from the line above is missing.",
                                f"Where did the {fmt(t)} go? It has to move, not vanish."))
        elif op["op"] == "divide":
            a = op["by"]
            mult = a.q != 1 and a.p == 1   # x/4 = 3: the step is "multiply by 4"
            verb, what = ("multiplied", f"multiply by {fmt(1 / a)}") if mult else ("divided", f"divide by {fmt(a)}")
            if prev_r != 0:
                choices.append(("one side only", (x, prev_r),
                                f"Both sides must be {verb} by {fmt(1 / a) if mult else fmt(a)}, not only the left.",
                                "Whatever you do to one side, do to the other side too.",
                                f"You {verb} the left side by {fmt(1 / a) if mult else fmt(a)}; the right side needs the same."))
            wrong = sp.nsimplify(prev_r / a) + rng.choice([-1, 1, 2])
            choices.append(("arithmetic", (x, wrong),
                            f"{fmt(prev_r)} {'times' if mult else 'divided by'} {fmt(1 / a) if mult else fmt(a)} is not {fmt(wrong)}.",
                            f"Recheck the last step: {what}.",
                            f"Work out {fmt(prev_r)} {'times' if mult else 'divided by'} {fmt(1 / a) if mult else fmt(a)} again."))
            if a < 0 and prev_r != 0:
                choices.append(("sign", (x, -sp.nsimplify(prev_r / a)),
                                "Dividing by a negative number changes the sign of the result.",
                                "Look again at the sign when dividing by a negative number.",
                                f"What is the sign of {fmt(prev_r)} divided by {fmt(a)}?"))
            if a != 1 and not mult and prev_r != 0 and sp.nsimplify(prev_r / a) != sp.nsimplify(a / prev_r):
                choices.append(("fraction", (x, sp.nsimplify(a / prev_r)),
                                f"The division is {fmt(prev_r)} over {fmt(a)}, not the other way round.",
                                "Check which number goes on top of the fraction.",
                                f"x times {fmt(a)} equals {fmt(prev_r)}; so x is {fmt(prev_r)} over what?"))
        elif op["op"] == "expand":
            # a(x + b): forget to multiply b
            for term in sp.Add.make_args(prev_l):
                if isinstance(term, sp.Mul) and any(isinstance(f, sp.Add) for f in term.args):
                    a_, inner = term.as_coeff_Mul()
                    if isinstance(inner, sp.Add) and a_ != 1:
                        bad = sp.expand(prev_l - term) + a_ * x + (inner - x)
                        who = "The minus sign" if a_ == -1 else fmt(a_)
                        choices.append(("distribution", (sp.expand(bad), prev_r),
                                        f"{who} must apply to every term inside the bracket.",
                                        f"Apply {who.lower()} to every term inside the bracket.",
                                        f"{who} times {fmt(inner - x)} is part of the product too; was it applied?"))
        if op["op"] in ("move", "expand") and prev_r.is_number and abs(prev_r) >= 10:
            # copying: a digit changes when the line is rewritten
            digits = str(abs(int(prev_r)))
            j = rng.randrange(len(digits))
            d2 = str((int(digits[j]) + rng.randint(1, 8)) % 10)
            copied = int(digits[:j] + d2 + digits[j + 1:]) * (1 if prev_r > 0 else -1)
            if copied != prev_r:
                choices.append(("copying", (prev_l, sp.Integer(copied)),
                                f"The right side was copied as {copied}; the line above has {fmt(prev_r)}.",
                                "Compare this line with the one above; a number was copied differently.",
                                f"Look at the right-hand side: is {copied} what the line above says?"))
        if not choices:
            continue
        mistake, (bl, br), reason, hint, hint2 = rng.choice(choices)
        if same_solutions((bl, br), (prev_l, prev_r)):
            continue   # the plant was harmless; try another
        rest, _ = solve_linear(bl, br)
        lines = trace["lines"][:i] + [eq_text(bl, br)] + [eq_text(l, r) for l, r in rest]
        n = len(lines)
        verdicts = ["correct"] * i + ["error"] + ["consistent"] * (n - i - 1)
        mistakes = ["none"] * i + [mistake] + ["none"] * (n - i - 1)
        return lines, verdicts, mistakes, i, hint, hint2, reason
    return None


def same_solutions(state_a, state_b) -> bool:
    """Do two equations in x have the same solution set? (SymPy decides.)"""
    try:
        sa = sp.solveset(sp.Eq(*state_a), x, domain=sp.S.Reals)
        sb = sp.solveset(sp.Eq(*state_b), x, domain=sp.S.Reals)
        return sa == sb
    except Exception:
        return False


# ------------------------------------------------------------------ non-linear families (hand-written chains)


def quadratic_trace(rng):
    p, q = rnd_nonzero(rng, -7, 7), rnd_nonzero(rng, -7, 7)
    while p == q:
        q = rnd_nonzero(rng, -7, 7)
    b, c = p + q, p * q
    poly = x ** 2 + b * x + c
    f1, f2 = x + p, x + q
    lines = [eq_text(poly, 0), f"({fmt(f1)})({fmt(f2)}) = 0", f"{fmt(f1)} = 0 or {fmt(f2)} = 0", f"x = {num(-p)} or x = {num(-q)}"]
    return {"kind": "quadratic", "title": "Solve for x", "lines": lines, "p": p, "q": q, "b": b, "c": c}


def plant_quadratic(rng, t):
    p, q, b, c = t["p"], t["q"], t["b"], t["c"]
    lines = list(t["lines"])
    i = rng.choice([1, 3])
    if i == 1:
        # wrong factor pair: product right, sum wrong (arithmetic) or a sign flipped in one factor (sign)
        if rng.random() < 0.5:
            wp, wq = -p, q
            mistake, reason = "sign", f"The factors must add to {num(b)}; the sign in one bracket is off."
            hint, hint2 = "Check the signs inside the brackets against the middle term.", f"Multiply the brackets back out: do you get {fmt(b * x)} in the middle?"
        else:
            # keep the sum, break the product
            wp, wq = p + 1, q - 1
            mistake, reason = "arithmetic", f"These factors multiply to {num(wp * wq)}, not {num(c)}."
            hint, hint2 = "Check that the two numbers in the brackets multiply to the constant term.", f"The brackets must multiply to {num(c)} and add to {num(b)}; recheck the pair."
        if wp * wq == c and wp + wq == b:
            return None
        new = [f"({fmt(x + wp)})({fmt(x + wq)}) = 0", f"{fmt(x + wp)} = 0 or {fmt(x + wq)} = 0", f"x = {num(-wp)} or x = {num(-wq)}"]
        lines = lines[:1] + new
        verdicts = ["correct", "error", "consistent", "consistent"]
        mistakes = ["none", mistake, "none", "none"]
        return lines, verdicts, mistakes, 1, hint, hint2, reason
    # i == 3: solving a bracket with the wrong sign, or dropping a root
    if rng.random() < 0.5:
        lines[3] = f"x = {num(p)} or x = {num(-q)}"
        mistake, reason = "sign", f"If {fmt(x + p)} = 0 then x is {num(-p)}, not {num(p)}."
        hint, hint2 = "Check the sign when solving one of the brackets.", f"{fmt(x + p)} = 0: move {num(p)} across; what sign does it get?"
    else:
        lines[3] = f"x = {num(-p)}"
        mistake, reason = "dropped term", "The second bracket also gives a solution; one root is missing."
        hint, hint2 = "A quadratic can have two solutions; one is missing.", f"The bracket {fmt(x + q)} = 0 gives its own value of x."
    return lines, ["correct", "correct", "correct", "error"], ["none", "none", "none", mistake], 3, hint, hint2, reason


def derivative_trace(rng):
    a, n = rnd_nonzero(rng, -6, 6), rng.randint(2, 5)
    b, m = rnd_nonzero(rng, -9, 9), rng.randint(1, n - 1) if n > 1 else 1
    c = rng.randint(-9, 9)
    f = a * x ** n + b * x ** m + c
    d1_terms = [f"{fmt(a * n)}x^{n - 1}" if n - 1 > 1 else f"{fmt(a * n)}x", f"{fmt(b * m)}x^{m - 1}" if m - 1 > 1 else (f"{fmt(b * m)}x" if m - 1 == 1 else f"{fmt(b * m)}")]
    d = sp.diff(f, x)
    lines = [f"f(x) = {fmt(f)}", f"f'(x) = {fmt(a)} * {n}x^{n - 1} {signed(b)} * {m}x^{m - 1}".replace("x^1", "x").replace("x^0", ""), f"f'(x) = {fmt(d)}"]
    return {"kind": "derivative", "title": "Differentiate", "lines": lines, "a": a, "n": n, "b": b, "m": m, "c": c, "f": f, "d": d}


def plant_derivative(rng, t):
    a, n, b, m, c, f = t["a"], t["n"], t["b"], t["m"], t["c"], t["f"]
    lines = list(t["lines"])
    kind = rng.choice(["exponent", "arithmetic", "dropped term", "other"])
    if kind == "exponent":
        wrong = a * n * x ** n + sp.diff(b * x ** m, x)
        reason, hint, hint2 = f"The power rule lowers the exponent: x^{n} differentiates to a multiple of x^{n - 1}.", "Look at the exponent after applying the power rule.", f"What happens to the exponent when you differentiate x^{n}?"
    elif kind == "arithmetic":
        wrong = (a * n + rng.choice([-1, 1, 2])) * x ** (n - 1) + sp.diff(b * x ** m, x)
        reason, hint, hint2 = f"The coefficient of the first term should be {fmt(a)} times {n}.", "Recheck the multiplication of the coefficient by the exponent.", f"Work out {fmt(a)} times {n} again."
    elif kind == "dropped term":
        wrong = sp.diff(a * x ** n, x)
        reason, hint, hint2 = f"The derivative of {fmt(b * x ** m)} is missing.", "One term of the function was not differentiated.", f"Each term gets differentiated; what is the derivative of {fmt(b * x ** m)}?"
    else:
        if c == 0:
            return None
        wrong = sp.diff(f, x) + c
        kind = "other"
        reason, hint, hint2 = f"The constant {num(c)} differentiates to 0; it should not remain.", "Think about what happens to a constant when you differentiate.", f"What is the derivative of the constant {num(c)}?"
    if sp.simplify(wrong - t["d"]) == 0:
        return None
    lines = lines[:2] + [f"f'(x) = {fmt(wrong)}"]
    return lines, ["correct", "correct", "error"], ["none", "none", kind], 2, hint, hint2, reason


def integral_trace(rng):
    a, n = rnd_nonzero(rng, -6, 6), rng.randint(1, 4)
    b = rnd_nonzero(rng, -9, 9)
    f = a * x ** n + b
    F = sp.integrate(f, x)
    lines = [f"∫ ({fmt(f)}) dx", f"= {fmt(a)}x^{n + 1}/{n + 1} {signed(b)}x + C", f"= {fmt(F)} + C"]
    if lines[2] == lines[1]:
        lines = lines[:2]
    return {"kind": "integral", "title": "Integrate", "lines": lines, "a": a, "n": n, "b": b, "F": F}


def plant_integral(rng, t):
    a, n, b, F = t["a"], t["n"], t["b"], t["F"]
    lines = list(t["lines"])
    kind = rng.choice(["exponent", "fraction", "dropped term"])
    if kind == "exponent":
        lines[1] = f"= {fmt(a)}x^{n}/{n} {signed(b)}x + C"
        wrong = sp.nsimplify(a * x ** n / n + b * x)
        reason, hint, hint2 = f"Integrating x^{n} raises the exponent to {n + 1}.", "Look at the exponent after integrating.", f"What exponent does x^{n} get after integration, and what do you divide by?"
    elif kind == "fraction":
        lines[1] = f"= {fmt(a)}x^{n + 1}/{n} {signed(b)}x + C"
        wrong = sp.nsimplify(a * x ** (n + 1) / n + b * x)
        reason, hint, hint2 = f"After raising the exponent to {n + 1}, divide by {n + 1}, not {n}.", "Check what you divide by after raising the exponent.", f"x^{n} becomes x^{n + 1} over what?"
    else:
        lines[1] = f"= {fmt(a)}x^{n + 1}/{n + 1} + C"
        wrong = sp.nsimplify(a * x ** (n + 1) / (n + 1))
        reason, hint, hint2 = f"The integral of {fmt(b)} is missing.", "One term of the integrand was not integrated.", f"Every term gets integrated; what is the integral of {fmt(b)}?"
    if sp.simplify(wrong - F) == 0:
        return None
    final = f"= {fmt(wrong)} + C"
    if final == lines[1]:
        return lines[:2], ["correct", "error"], ["none", kind], 1, hint, hint2, reason
    lines = lines[:2] + [final]
    return lines, ["correct", "error", "consistent"], ["none", kind, "none"], 1, hint, hint2, reason


def system_trace(rng):
    xs, ys = rnd_nonzero(rng, -5, 5), rnd_nonzero(rng, -5, 5)
    a1, b1 = rnd_nonzero(rng, -5, 5), rnd_nonzero(rng, -5, 5)
    a2, b2 = rnd_nonzero(rng, -5, 5), rnd_nonzero(rng, -5, 5)
    if a1 * b2 - a2 * b1 == 0:
        return None
    c1, c2 = a1 * xs + b1 * ys, a2 * xs + b2 * ys
    e1, e2 = a1 * x + b1 * y, a2 * x + b2 * y
    k1, k2 = abs(b2), abs(b1)
    if (b1 * k1) * (b2 * k2) > 0:
        k2 = -k2
    # k1*e1 + k2*e2 eliminates y
    left = sp.expand(k1 * e1 + k2 * e2)
    right = k1 * c1 + k2 * c2
    coef = left.coeff(x)
    lines = [eq_text(e1, c1), eq_text(e2, c2), f"{eq_text(sp.expand(k1 * e1), k1 * c1)}", f"{eq_text(sp.expand(k2 * e2), k2 * c2)}",
             eq_text(left, right), f"x = {num(xs)}", eq_text(a1 * xs + b1 * y, c1), f"y = {num(ys)}"]
    return {"kind": "system", "title": "Solve the system", "lines": lines, "k": (k1, k2), "e": (e1, e2), "c": (c1, c2), "left": left, "right": right, "coef": coef, "xs": xs, "ys": ys, "a1": a1, "b1": b1}


def plant_system(rng, t):
    lines = list(t["lines"])
    k1, k2 = t["k"]
    (e1, e2), (c1, c2) = t["e"], t["c"]
    i = rng.choice([2, 4, 5, 7])
    if i == 2:
        bad = sp.expand(k1 * e1 - k1 * (e1.coeff(y)) * y + e1.coeff(y) * y)   # multiplied the x term only
        lines[2] = eq_text(bad, k1 * c1)
        kind, reason = "distribution", f"Multiplying by {k1} has to apply to every term of the equation."
        hint, hint2 = f"Multiply every term by {k1}, on both sides.", f"The y term and the right side also get multiplied by {k1}; check them."
        verdicts = ["correct", "correct", "error"] + ["consistent"] * 5
    elif i == 4:
        bad_left = sp.expand(k1 * e1 - k2 * e2)
        lines[4] = eq_text(bad_left, k1 * c1 - k2 * c2)
        kind, reason = "sign", "The two equations should be added so that the y terms cancel; here they were subtracted."
        hint, hint2 = "Check whether adding or subtracting the equations removes y.", f"The y terms are {fmt(k1 * e1.coeff(y) * y)} and {fmt(k2 * e2.coeff(y) * y)}; which operation makes them cancel?"
        verdicts = ["correct"] * 4 + ["error"] + ["consistent"] * 3
    elif i == 5:
        wrong = t["xs"] + rng.choice([-2, -1, 1, 2])
        lines[5] = f"x = {num(wrong)}"
        kind, reason = "arithmetic", f"{fmt(t['right'])} divided by {fmt(t['coef'])} is not {num(wrong)}."
        hint, hint2 = "Recheck the division that gives x.", f"Work out {fmt(t['right'])} divided by {fmt(t['coef'])} again."
        verdicts = ["correct"] * 5 + ["error"] + ["consistent"] * 2
    else:
        wrong = t["ys"] + rng.choice([-2, -1, 1, 2])
        lines[7] = f"y = {num(wrong)}"
        kind, reason = "arithmetic", "The value of y does not satisfy the substituted equation."
        hint, hint2 = "Recheck the last step that gives y.", f"Put x = {num(t['xs'])} into the first equation again and solve for y slowly."
        verdicts = ["correct"] * 7 + ["error"]
    mistakes = ["none"] * len(lines)
    mistakes[i] = kind
    return lines, verdicts, mistakes, i, hint, hint2, reason


# ------------------------------------------------------------------ assembling samples

FAMILIES = [("linear", family_linear, 3), ("bracket", family_bracket, 2), ("two_sided", family_two_sided, 2), ("fraction", family_fraction, 1),
            ("quadratic", None, 2), ("derivative", None, 1), ("integral", None, 1), ("system", None, 1)]

SUMMARY_OK = ["Every step follows from the one before. Nice work.", "All steps check out; keep going like this.",
              "Clean work from start to finish."]
SUMMARY_ERR = {"sign": "Watch the signs when terms cross the equals sign.", "arithmetic": "The method is right; slow down on the arithmetic.",
               "distribution": "Multiply every term inside the brackets.", "dropped term": "Check that no term goes missing between lines.",
               "one side only": "Whatever you do to one side, do to the other.", "exponent": "Keep an eye on the exponents.",
               "fraction": "Take care with the fraction.", "copying": "Copy each line carefully from the one above.",
               "other": "One step needs another look; the rest is fine."}


def one_problem(rng, want_error: bool):
    """One problem's lines and labels. Returns dict with lines, verdicts, mistakes, error index (or None), hints, reason."""
    for _ in range(30):
        name, fam, _ = rng.choices(FAMILIES, weights=[w for _, _, w in FAMILIES])[0]
        if fam:
            t = linear_trace(rng, fam)
            planter = plant_linear
        else:
            t = {"quadratic": quadratic_trace, "derivative": derivative_trace, "integral": integral_trace, "system": system_trace}[name](rng)
            planter = {"quadratic": plant_quadratic, "derivative": plant_derivative, "integral": plant_integral, "system": plant_system}[name]
        if not t:
            continue
        if not want_error:
            n = len(t["lines"])
            return {"family": name, "lines": t["lines"], "verdicts": ["correct"] * n, "mistakes": ["none"] * n, "error": None, "hint": "", "hint2": "", "reason": ""}
        planted = planter(rng, t)
        if planted:
            lines, verdicts, mistakes, i, hint, hint2, reason = planted
            return {"family": name, "lines": lines, "verdicts": verdicts, "mistakes": mistakes, "error": i, "hint": hint, "hint2": hint2, "reason": reason}
    return None


def make_sample(rng):
    """A page: one problem, or two problems one after the other (the second is a "new problem")."""
    problems = [one_problem(rng, rng.random() < 0.7)]
    if rng.random() < 0.15:
        problems.append(one_problem(rng, rng.random() < 0.5))
    problems = [p for p in problems if p]
    if not problems:
        return None
    lines, out = [], []
    first_error = None
    for k, p in enumerate(problems):
        offset = len(lines)
        for j, (text, v, m) in enumerate(zip(p["lines"], p["verdicts"], p["mistakes"])):
            idx = offset + j
            entry = {"index": idx, "verdict": v, "mistake": m, "reason": "", "hint": "", "hint2": ""}
            if j == 0 and k > 0:
                entry["reason"] = "New problem: a fresh start, judged on its own."
            if v == "error":
                entry["reason"], entry["hint"], entry["hint2"] = p["reason"], p["hint"], p["hint2"]
                if first_error is None:
                    first_error = (idx, m)
            elif v == "consistent":
                entry["reason"] = f"Follows from line {idx} as written; the slip was on line {offset + p['error'] + 1}."
            out.append(entry)
            lines.append(text)
    summary = rng.choice(SUMMARY_OK) if first_error is None else SUMMARY_ERR.get(first_error[1], SUMMARY_ERR["other"])
    return {"families": [p["family"] for p in problems], "lines": lines, "target": {"lines": out, "summary": summary}}


PROMPT = """Judge a student's written math line by line (each line against the one above; the first line of a problem is given).
Verdicts: correct, error (the mistake first appears here), consistent (follows from a line that was already wrong).
Give mistake, reason, hint and hint2 (never the correct value) per line, and a one-sentence summary, as JSON.

Student's lines:
"""


def to_chat(sample: dict) -> dict:
    user = PROMPT + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(sample["lines"]))
    return {"prompt": user, "response": json.dumps(sample["target"], ensure_ascii=False), "families": sample["families"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if args.show:
        for _ in range(args.show):
            s = make_sample(rng)
            if not s:
                continue
            print("families:", s["families"])
            for line, t in zip(s["lines"], s["target"]["lines"]):
                print(f"  {t['index'] + 1}. {line:32} [{t['verdict']:10}] {t['mistake']:14} {t['reason']}")
                if t["hint"]:
                    print(f"      hint: {t['hint']}\n      hint2: {t['hint2']}")
            print("  summary:", s["target"]["summary"], "\n")
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from collections import Counter
    fam, verd, mist = Counter(), Counter(), Counter()
    written = 0
    with out.open("w") as f:
        while written < args.n:
            s = make_sample(rng)
            if not s:
                continue
            f.write(json.dumps(to_chat(s), ensure_ascii=False) + "\n")
            written += 1
            fam.update(s["families"])
            for t in s["target"]["lines"]:
                verd[t["verdict"]] += 1
                if t["mistake"] != "none":
                    mist[t["mistake"]] += 1
    print(f"{written} samples -> {out}")
    print("families:", dict(fam))
    print("verdicts:", dict(verd))
    print("mistakes:", dict(mist))


if __name__ == "__main__":
    main()
