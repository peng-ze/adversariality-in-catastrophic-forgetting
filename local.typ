#import "templates/defs.typ": *
#import "templates/boxes.typ": *


#let Xs=$cal(X)$
#let Ys=$cal(Y)$
#let sys=$size(Ys)$
#let input=$vec(x)$
#let Input=$vec(X)$
#let models=$cal(F)$
#let task=$T$
#let param=$vec(theta)$
#let loss=$ell$
#let Loss=$hat(cal(L))$
#let tLoss(task-index, parameter)=$Loss_(#task-index)(#parameter)$
#let grad = $nabla$
#let representation=$vec(z)$
#let repr=representation
#let Fisher=$F$
#let correlation = $vec(r)$
#let class = $vec(c)$
#let noise = $vec(xi)$

#let hint(x) = text(fill: gray)[$(#x) quad$]
#let wrt = [w.r.t.]
#let ie = [i.e., ]
#let eg = [e.g., ]
#let onehot = $vec(e)_(y_2)$
#let unit = $vec(e)$
#let one=$vec(1)$
#let erank="erank"
#let va = $vec(a)$
#let vu = $vec(u)$
#let vb =$vec(b)$
#let regularized = $cal(R)$
#let rank=$"rank"$
#let vv=$vec(v)$