# Parametric curve fitting

## What this is

Given 1500 data points from `xy_data.csv`, I needed to find three unknowns (theta, M, X) in these parametric equations:

```
x = t * cos(theta) - e^(M|t|) * sin(0.3t) * sin(theta) + X
y = 42 + t * sin(theta) + e^(M|t|) * sin(0.3t) * cos(theta)
```

where t ranges from 6 to 60.

## Answer

```
theta = 30 degrees (pi/6 radians)
M     = 0.03
X     = 55
```

Desmos-compatible form:

```
\left(t\cdot\cos\left(\frac{\pi}{6}\right)-e^{0.03\left|t\right|}\cdot\sin\left(0.3t\right)\sin\left(\frac{\pi}{6}\right)+55,\ 42+t\cdot\sin\left(\frac{\pi}{6}\right)+e^{0.03\left|t\right|}\cdot\sin\left(0.3t\right)\cos\left(\frac{\pi}{6}\right)\right)
```

## How I solved it

If you stare at the two equations long enough, you notice they're hiding a rotation. Define u = t and v = e^(M|t|) * sin(0.3t). Then the equations become:

```
x - X = u*cos(theta) - v*sin(theta)
y - 42 = u*sin(theta) + v*cos(theta)
```

That's just a 2D rotation of the vector (u, v) by angle theta. You can invert it:

```
u = (x - X)*cos(theta) + (y - 42)*sin(theta)
v = -(x - X)*sin(theta) + (y - 42)*cos(theta)
```

So for the right values of theta, M, and X, every data point should give back a u (which equals t, between 6 and 60) and a v that matches e^(M*|u|) * sin(0.3*u).

I turned that into a least-squares problem: minimize the squared difference between the recovered v and the predicted v across all 1500 points. Used differential evolution from scipy to search the whole parameter space, then polished with Nelder-Mead.

The optimizer converged with residuals on the order of 1e-5. The recovered t values land in [6.05, 60.00], right where they should be.

## Plot

See `curve_fit_result.png`. Left side shows the fitted curve on top of the data points. Right side shows the residuals, which are tiny.

## Files

- `solve_curve.py` is the solver
- `xy_data.csv` is the input data (1500 points)
- `curve_fit_result.png` is the plot of the fit
- `README.md` is this file

## Running it

```bash
pip install numpy pandas scipy matplotlib
python solve_curve.py
```
