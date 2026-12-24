"""The solver against itself at half the step, and rest and holding states without input."""

from cells import *

g = template()
fine = []
for i in range(0, 206, 20):
    m = model(i)
    v0, inj = hold(m, -70.0, "soma")
    assert abs(v0).max() < 1e-9 and abs(inj) < 1e-6
    s = longest_path(m, 3)[0]
    for a in (s[:4], s[5:]):
        new = respond(m, a, g, v0, -75.0)
        half = respond(m, a, template(2 * N, DT / 2), v0, -75.0, DT / 2).reshape(-1, 2).mean(1)
        fine.append(abs(half - new).max() / new.max())
print("largest relative difference to half the step", max(fine))
m = model(4)
for mode in ("uniform", "soma"):
    for V in (-80, -60, -50):
        v0, inj = hold(m, V, mode)
        quiet = respond(m, [0], 0 * g, v0, -75.0)
        print(
            mode,
            V,
            "mV, soma current",
            round(inj, 1),
            "pA, dendrites",
            (v0 - 70).min().round(1),
            "to",
            (v0 - 70).max().round(1),
            "mV, drift",
            abs(quiet).max(),
        )
