#import "templates/defs.typ": *
#set page(width: 16cm, height: auto, margin: 1.5cm)
#set heading(numbering: "1.")
#let default_fonts=("Source Han Serif SC", "Source Han Sans SC", )

#align(center)[
  #set text(size: 18pt)
  天堂有路你不走，地狱无门你自投
]

= Preliminary

#let Xs=$cal(X)$
#let Ys=$cal(Y)$
#let input=$vec(x)$
#let Input=$vec(X)$
#let models=$cal(F)$
#let task=$T$
#let param=$vec(theta)$
#let loss=$ell$
#let Loss=$hat(cal(L))$
#let tLoss(task-index, parameter)=$Loss_(#task-index)(#parameter)$
#let grad = $nabla$
#let wrt = [w.r.t.]
#let representation=$vec(z)$
#let repr=representation
#let Fisher=$F$


- Sample:
  - Sample and its space:  $input in Xs$
  - Label space:  $y in Ys$
- Task:
  - Single task: $task = {(input_i, y_i)}_(i=1)^n$
  - Tasks: $task_1, task_2, dots$
    - When sampling samples from tasks, we denote random variables $(Input_i, Y_i) ~ task_i$ with subscript indicating their belonging task.
- Model: 
  - Architecture: $f in (Theta times Xs -> Ys) =: models$, written as $f_(param)(input)$
  - Parameter: $param in Theta = reals^d$
    - Parameter after $task_i$: $param_i$
- Losses:
  - Single loss: $loss: Ys times Ys -> reals$
    - $loss(param, input, y) := loss(f_(param)(input), y)$ for convenience
  - Empirical loss: $Loss(param, task) := 1/abs(task) sum_((input, y) in task) loss(f_(param)(input), y)$
  - Task empirical loss: $tLoss(i, param) := Loss(param, task_i)$

== Assumptions

Architecture $f$ is fixed.

=== Deep Linear Network

$f$ is Deep Linear Network, i.e., 
$
  representation := f_(param)(input) := W_L W_(L-1) dots W_2 W_1 input.
$
and the parameter $param := (vectorize(W_1), dots, vectorize(W_L))$

#TODO[Residual Connection]

=== Cross Entropy Loss

== Fisher Information Matrix

The Fisher Information Matrix on $T_i$ of $param$ is: 

$
  Fisher(param, task_i)
  := ex(p: Input_i ~ task_i\, Y'~f(Input; param),grad_param log f(Y'|Input_i; param) grad_param log p(Y'|Input_i; param)^top)
$

= Gradients

Gradient of individual sample #wrt a single layer's parameters $vectorize(W_i)$ is
$
  grad_W_i ell(param, input, y)
  =&  (W_(i+1) dots W_L^top grad_repr ell) kronecker (W_(i-1) dots W_1 input).
$
Therefore, the gradient is
$
  grad_param ell(param, input, y)
  =&  [(W_(i+1)^top dots W_L^top grad_repr ell) kronecker (W_(i-1) dots W_1 input)]_(i=1)^L
$

= Fisher Information

