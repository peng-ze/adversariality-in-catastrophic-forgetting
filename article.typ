#import "templates/defs.typ": *
#set page(paper: "a4", margin: 1.5cm)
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
#let representation=$vec(z)$
#let repr=representation
#let Fisher=$F$
#let correlation = $vec(r)$
#let class = $vec(c)$
#let noise = $vec(xi)$

#let hint(x) = text(fill: gray)[$(#x) quad$]
#let wrt = [w.r.t.]
#let ie = [i.e., ]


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
- Conveniences:
  - Given a series of matrices $A_1, A_2, dots, $ and two numbers $l<=r$, denote $A_(l:r) := A_l A_(l+1) dots A_r$ and $A_(r:l) := A_r A_(r-1) dots A_(l+1) A_l$
    - By $A_(a:b)^top$, we mean $(A_(a:b))^top$.


== Assumptions

Architecture $f$ is fixed.

=== Deep Linear Network

$f$ is Deep Linear Network, i.e., 
$
  representation := f_(param)(input) := W_L W_(L-1) dots W_2 W_1 input = W_(L:1) input.
$
and the parameter $param := (vectorize(W_1), dots, vectorize(W_L))$.


#TODO[Residual Connection]

=== Cross Entropy Loss

The output is
$
  p(y| input; param) := softmax(class):= softmax(C representation)_y = softmax(C W_(L:1) input)_y.
$
and the loss is defined by
$
  loss(f_(param)(input), y) := -log softmax(C f_(param)(input))_y = -log p(y| input; param) 
$


== Fisher Information Matrix

The Fisher Information Matrix on $T_i$ of $param$ is: 

$
  Fisher(param, task_i)
  := ex(p: Input_i ~ task_i\, Y'~p(Input; param),grad_param log p(Y'|Input_i; param) grad_param log p(Y'|Input_i; param)^top)
$

== Alignment Metric

We intend to study the alignment between the gradient of the new task and the sharp directions of old task Fisher/Hessian, #ie the alignment between a vector $vec(u) in reals^d$ and the top eigenvectors of a real-symmetric matrix $A in reals^(d times d)$.

First consider the situation where the vector is unitary, i.e., $norm(vec(u)) = 1$.
The following heuristic metric can measure the difference between the vector's actual projections and the uniform projection over all eigenvectors:
$
  d dot (vec(u)^top A vec(u))/trace(A) = (sum_i lambda_i dot inner(v_i, vec(u))^2)/(sum_i lambda_i dot 1/d).
$
Noting that $inner(v_i, u)^2 >= 0$ and $sum_i inner(v_i, u)^2 = norm(u)^2 = 1$, the squared inner product can be seen as a probability distribution over the eigenvectors, while $1/d$ is the uniform distribution.
Therefore, $d dot (vec(u)^top A vec(u))/trace(A)$ can be seen as the ratio between the "expected" eigenvalue of the actual projection distribution and the uniform "unbiased" distribution.
As a result, if $u$ uniformly projects onto all eigenvectors, then the metric is exactly 1, while if $vec(u)$ favors top eigenvectors, then metric will be $>> 1$.

For non-unitary vectors, we can simply normalize it since the norm is not relevant to "alignment", giving
$
  d dot (vec(u)^top A vec(u))/(trace(A) dot norm(vec(u))^2).
$

Sometimes $vec(u)$ will be random. Since division does not commute with expectation, we use the following metric:
$
  d dot (ex(vec(u)^top A vec(u))) / (trace(A) dot  ex(norm(vec(u))^2)).
$
It will be much easier if the random vector $vec(u)$ is normalized.

#TODO[Whether to use $A^top A$ instead of $A$ to deal negative eigenvalues and non-symmetric matrices.]
#TODO[More direct metrics.]

= Gradients

#let gradz=$grad_repr ell$
#let gradc=$grad_class ell$

Gradient of individual sample #wrt a single layer's parameters $vectorize(W_i)$ is
$
  grad_vectorize(W_i) ell(param, input, y)
  =&  (W_(i+1)^top dots W_L^top grad_repr ell) kronecker (W_(i-1) dots W_1 input) \
  =&  (W_(L:i+1)^top gradz) kronecker (W_(i-1:1) input) \
  hint((A kronecker B)(C kronecker D) = (A C) kronecker (B D))
  =&  (W_(L:i+1)^top  kronecker W_(i-1:1)) times (gradz kronecker input)
$
Letting "gradient-input correlation" be $correlation := gradz kronecker input$, the gradient is
$
  grad_param ell(param, input, y)
  =&  [(W_(L:i+1)^top  kronecker W_(i-1:1)) times correlation]_(i=1)^L
  =&  [W_(L:i+1)^top  kronecker W_(i-1:1)]_(i=1)^L times correlation
$

Given a list of matrices $A_1, A_2, dots$, let
$
  A_(a:i:b) := A_(a:!=i)^top kronecker A_(!=i: b).
$
Therefore, the gradient can be written as
$
  grad_param ell(param, input, y)
  =&  [W_(L:i:1)]_(i=1)^L times correlation
$

== Fisher Information

The Fisher Information Matrix on $T_k$ of $param$ is:
$
  Fisher(param, task_k)
  :=& ex(p: Input_k ~ task_k\, Y'~f(Input_k; param),grad_param log p(Y'|Input_k; param) grad_param log p(Y'|Input_k; param)^top).
  =&  ex([W_(L:i:1)]_i correlation'_k correlation'^top_k [W_(L:i:1)]_i^top).
$
// Focusing on the outer product, we have
// $
      // grad_param log p(y|input; param) grad_param log p(y|input; param)^top
  // :=& grad_param loss(param, input, y) grad_param loss(param, input, y)^top\
  // =&  [(W_(L:i+1)^top gradz) kronecker (W_(i-1:1) input)]_i times [(W_(L:j+1)^top gradz) kronecker (W_(j-1:1) input)]_j^top\
  // =&  [((W_(L:i+1)^top gradz) kronecker (W_(i-1:1) input)) times ((W_(L:j+1)^top gradz) kronecker (W_(j-1:1) input))^top]_(i, j)\
// hint((A kronecker B)^top = A^top kronecker B^top)
  // =&  [((W_(L:i+1)^top gradz) kronecker (W_(i-1:1) input)) times ((W_(L:j+1)^top gradz)^top kronecker (W_(j-1:1) input)^top)]_(i, j)\
// hint((A kronecker B)(C kronecker D) = (A C) kronecker (B D))
  // =&  [((W_(L:i+1)^top gradz)  (W_(L:j+1)^top gradz)^top) kronecker ( (W_(i-1:1) input)(W_(j-1:1) input)^top)]_(i, j)\
  // =&  [(W_(L:i+1)^top gradz gradz^top W_(L:j+1)) kronecker ( W_(i-1:1) input input^top W_(j-1:1)^top)]_(i, j)\
// $

// For a $T_1$ sample $(input_1, y_1')$ and a $T_2$ sample $(input_2, y_2)$, multiplying the old Fisher instance outer product and the new gradient, we have
// $
  // & (grad_param log p(y'_1|input_1; param) grad_param log p(y'_1|input_1; param)^top times grad_param ell(param, input_2, y_2))_i\
  // =& sum_j ((W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1) input_1)) times ((W_(L:j+1)^top gradz_1) kronecker (W_(j-1:1) input_1))^top times ((W_(L:j+1)^top gradz_2) kronecker (W_(j-1:1) input_2))\ 
  // =& sum_j ((W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1) input_1)) times ((W_(L:j+1)^top gradz_1)^top kronecker (W_(j-1:1) input_1)^top) times ((W_(L:j+1)^top gradz_2) kronecker (W_(j-1:1) input_2))\ 
  // =& sum_j ((W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1) input_1)) times ((W_(L:j+1)^top gradz_1)^top (W_(L:j+1)^top gradz_2)) kronecker ((W_(j-1:1) input_1)^top (W_(j-1:1) input_2))\ 
  // =& sum_j inner(W_(L:j+1)^top gradz_1, W_(L:j+1)^top gradz_2) dot inner(W_(j-1:1) input_1,W_(j-1, 1) input_2) dot ((W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1) input_1)) \ 
// $

= Intuition

Regarding alignment and product, we recall the power iteration method that computes the top eigenvector of a matrix, which is essentially
$
  v_max \u{2AF3} A^k vec(x) = sum_i lambda_i^k inner(v_i, vec(x)) dot v_i
$
where $k$ is large and $vec(x)$ is randomly selected.
Therefore, with $k=1$, $A vec(x)$ has a tendency to move $vec(x)$ towards the direction of the top eigenvector.
Such product can be found in both the gradient and the Fisher, moving the gradient and the top Fisher eigenvector towards alignment with the top eigenvector of $[W_(L:i:1)]_i$ and then towards alignment with each other.

However, such tendency toward alignment require that $vec(x)$ is not perpendicular to the top eigenvectors of $A$. 
Therefore, the following different settings use different assumptions to avoid such perpendicularity. 

= Random $task_2$ Setting

#assumption[
  Assume $task_1$ has only one sample.
]

#TODO[Remove the above assumption.]

Computing the alignment metric:
$
  d dot (ex(nabla loss_2^top Fisher_1 nabla loss_2)) / (trace(Fisher_1) dot  ex(norm(nabla loss_2)^2))
  =&  d dot (ex(correlation_2^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_1 correlation_1^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_2)) / (trace([W_(L:i:1)] correlation_1 correlation_1^top [W_(L:i:1)]_i^top) dot  ex(norm([W_(L:i:1)]_i correlation_2)^2))\
  =&  d dot (ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)) / (norm([W_(L:i:1)] correlation_1)^2 dot  ex(norm([W_(L:i:1)]_i correlation_2)^2))\
$

We assume that the classifier head $C$ is reinitialized when training on $task_2$ such that each element is I.I.D. drawn from $cal(N)(0, sigma^2)$.
We denote standard Gaussian vector by $noise ~ cal(N)(0, I)$. We may indicate independent copies by sub- or super-scripts without explicit declaration.

== $ex(norm([W_(L:i:1)]_i correlation_2)^2)$

$
  ex(norm([W_(L:i:1)]_i correlation_2)^2)
  =&  ex(correlation_2^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_2) 
  =  ex(sum_i correlation_2^top W_(L:i:1)^top W_(L:i:1) correlation_2) \
  =&  sum_i ex((gradz_2 kronecker input_2)^top (W_(L:i+1)^top kronecker W_(i-1:1))^top (W_(L:i+1)^top kronecker W_(i-1, 1)) (gradz_2 kronecker input_2))\
  =&  sum_i ex((gradz_2^top kronecker input_2^top) (W_(L:i+1) kronecker W_(i-1:1)^top) (W_(L:i+1)^top kronecker W_(i-1, 1)) (gradz_2 kronecker input_2))\
  =&  sum_i ex(((gradz_2^top W_(L:i+1)) kronecker (input_2^top W_(i-1:1)^top)) ((W_(L:i+1)^top  gradz_2) kronecker (W_(i-1:1) input_2)))\
  =&  sum_i ex((gradz_2^top W_(L:i+1)  W_(L:i+1)^top  gradz_2) kronecker (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =&  sum_i ex((gradz_2^top W_(L:i+1)  W_(L:i+1)^top  gradz_2) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
  =&  sum_i ex((gradc_2^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)).
$

Note that although $C$ is independent of everything else, $gradc_2$ is dependent on $input_2$.
Since $C$'s elements are Gaussian, we have $C^top gradc_2$ is also Gaussian *given $input_2$*:
$
  C_2^top gradc_2 | input_2 = sigma norm(gradc_2) dot noise | input_2
$
Therefore, we have
$
  ex(norm([W_(L:i:1)]_i correlation_2)^2)
  =&  sum_i ex(sigma^2 norm(gradc_2)^2 dot (noise W_(L:i+1)  W_(L:i+1)^top noise) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =&  sum_i ex(sigma^2 norm(gradc_2)^2 dot trace(W_(L:i+1) W_(L:i+1)^top) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =&  sigma^2 dot ex(norm(gradc_2)^2 dot input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2)\
  =&  sigma^2 dot trace(
      sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1) dot ex(norm(gradc_2)^2 input_2 input_2^top) 
  )
$

== $ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)$

Expanding the inner product is similar to the last subsection, #ie
$
  inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)
  =&  correlation_1^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_2
  =  sum_i correlation_1^top W_(L:i:1)^top W_(L:i:1) correlation_2 \
  =&  sum_i (gradz_1 kronecker input_1)^top (W_(L:i+1)^top kronecker W_(i-1:1))^top (W_(L:i+1)^top kronecker W_(i-1, 1)) (gradz_2 kronecker input_2)\
  =&  sum_i (gradz_1^top kronecker input_1^top) (W_(L:i+1) kronecker W_(i-1:1)^top) (W_(L:i+1)^top kronecker W_(i-1, 1)) (gradz_2 kronecker input_2)\
  =&  sum_i ((gradz_1^top W_(L:i+1)) kronecker (input_1^top W_(i-1:1)^top)) ((W_(L:i+1)^top  gradz_2) kronecker (W_(i-1:1) input_2))\
  =&  sum_i (gradz_1^top W_(L:i+1)  W_(L:i+1)^top  gradz_2) kronecker (input_1^top W_(i-1:1)^top W_(i-1:1) input_2)\
  =&  sum_i (gradz_1^top W_(L:i+1)  W_(L:i+1)^top  gradz_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2) \
  =&  sum_i (gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2)\
$
Here, $C_1$ is fixed after training on $task_1$ while $C_2$ is random.


Putting the inner product into the expected square, we have
$
  &ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)\
  =& ex((sum_i (gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2))^2)\
  =&  sum_i ex(gradc_2^top C_2  W_(L:i+1)  W_(L:i+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2 dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2)^2)\
    +&  2 sum_(i<j) ex(gradc_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2 dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2))\
$

For the first term, just like the last subsection, we have
$
  &sum_i ex(gradc_2^top C_2  W_(L:i+1)  W_(L:i+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2 dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2)^2)\
  =&  sigma^2 dot sum_i ex(noise^top W_(L:i+1)  W_(L:i+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top noise dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2)^2 dot norm(gradc_2)^2)\
  =&  sigma^2 dot sum_i ex(trace(W_(L:i+1)  W_(L:i+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2)^2 dot norm(gradc_2)^2)\
  =&  sigma^2 dot sum_i norm(W_(L:i+1)  W_(L:i+1)^top gradz_1)^2 dot  ex((input_1^top W_(i-1:1)^top W_(i-1:1) input_2)^2 dot norm(gradc_2)^2)\
$
And the second term:
$
  &2 sum_(i<j) ex(gradc_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2 dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2))\
  =& 2 sigma^2 sum_(i<j) ex(noise^top  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top noise dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2) dot norm(gradc_2)^2)\
  =& 2 sigma^2 sum_(i<j) trace(W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top) dot ex((input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2) dot norm(gradc_2)^2)\
$

== Correlation between $norm(gradc_2)^2$ and $input_2$

In the above subsections, the correlation between $input_2$ and $norm(gradc_2)^2$ becomes important.

To make the correlation feasible, we assume the new task is in fact regression:
#assumption[
  Assume the loss of $task_2$ is MSE, #ie $loss_2 (param, input_2, y_2) := norm(class_2 - vec(e)_(y_2))^2$.
]

As a result, 
$
  norm(gradc_2)^2
  =&  norm(2 (class_2 - vec(e)_(y_2)))^2
  =&  4 norm(class_2 - vec(e)_(y_2))^2
  =&  4 (norm(vec(e)_(y_2))^2 - 2 inner(C_2 repr_2, vec(e)_(y_2)) + norm(C_2 repr_2)^2).
$
By centeredness of $C_2$, we have
$
  1/4 ex(norm(gradc_2)^2 | input_2)
  =& 1 + ex(norm(C_2 repr_2)^2).
$
Also by Gaussianity of $C_2$, we have $(C_2 repr_2)_i | input_2 = sigma norm(repr_2) dot xi_i | input_2$ and $C_2 repr_2 | input_2 = sigma norm(repr_2) dot noise$, leading to
$
  ex(norm(gradc_2)^2 | input_2)
  =&  4 (1 + sigma^2 norm(repr_2)^2 dim repr)
  =&  4 (1 + sigma^2 norm(W_(L:1) input_2)^2 dot dim repr)
$

To simplify the coefficients, we now set $sigma$:
#assumption[
  $C_2$ is initialized by Kaiming or Xavier initialization with the fan-in mode, #ie
  $
    sigma^2 = 1/(dim repr_2).
  $
]
#assumption[
  Also assume $input_2 ~ cal(N)(0, I)$.
]

== Getting rid of $norm(gradc_2)^2$

With explicit forms of $norm(gradc_2)^2$, we now can get rid of it.

#TODO[
  $gradc_2$ 里也包含 $C_2$，但是前面的步骤中把 $gradc_2$ 视为和 $C_2$ 无关，然后只把 $C_2$ 期望掉了。
]

=== $ex(norm([W_(L:i:1)]_i correlation_2)^2)$

$
  &ex(norm([W_(L:i:1)]_i correlation_2)^2)\
  =&  sigma^2 dot ex(norm(gradc_2)^2 dot input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2)\
  =&  sigma^2 dot ex(4 (1 + sigma^2 norm(W_(L:1) input_2)^2 dot dim repr) dot input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2)\
  =&  4 sigma^2 dot ex(input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2) + 4 sigma^4 dim repr dot ex(norm(W_(L:1) input_2)^2 dot input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2)
$

The first term can be simplified as
$
  ex(input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2)
  =&  trace(sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))
  =&  sum_i norm(W_(L:i+1))^2 norm(W_(i-1:1))^2
$

The second term can be written as
$
  &ex(norm(W_(L:1) input_2)^2 dot input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2)\
  =& ex(input_2^top W_(L:1)^top W_(L:1) input_2 input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2),
$
which is a weighted fourth-order moment of Gaussian matrix $input_2$. By @lemma:moments with $A = W_(L:1)^top W_(L:1), B = I_1, C = sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1)$, we have 
$
  &ex(norm(W_(L:1) input_2)^2 dot input_2^top (sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))input_2)\
  =&  trace(W_(L:1)^top W_(L:1)) trace(sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1)) + 2 trace(W_(L:1)^top W_(L:1) sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))\
  =&  norm(W_(L:1))^2 sum_i norm(W_(L:i+1))^2 norm(W_(i-1:1))^2 + 2 trace(W_(L:1)^top W_(L:1) sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))\
$

Then we have
$
  &ex(norm([W_(L:i:1)]_i correlation_2)^2)\
  =&  4 sigma^2 dot sum_i norm(W_(L:i+1))^2 norm(W_(i-1:1))^2 + 4 sigma^2 dot norm(W_(L:1))^2 sum_i norm(W_(L:i+1))^2 norm(W_(i-1:1))^2 + 8 sigma^2 trace(W_(L:1)^top W_(L:1) sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))\
  =&  4 sigma^2 dot (norm(W_(L:1))^2 + 1) sum_i norm(W_(L:i+1))^2 norm(W_(i-1:1))^2 + 8 sigma^2 trace(W_(L:1)^top W_(L:1) sum_i norm(W_(L:i+1))^2 W_(i-1:1)^top W_(i-1:1))\
$

=== $ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)$

Previous computations for this term leaves two subterms. Here we focus on the subterm involving both $i$ and $j$. For the subterm only involving $i$, we can simply set $j = i$.

$
  &ex((input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2) dot norm(gradc_2)^2)\
  =& 4 dot ex((input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2) dot  (1 + norm(W_(L:1) input_2)^2)) \ 
  =& 4 inner(W_(i-1:1)^top W_(i-1:1) input_1, W_(j-1:1)^top W_(j-1:1) input_2) + 4 dot ex((input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2) dot norm(W_(L:1) input_2)^2),
$
among which, we have
$
  & ex((input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2) dot norm(W_(L:1) input_2)^2)\
  =&ex(input_2^top W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) input_2 input_2^top W_(L:1)^top W_(L:1) input_2)\
  =&  trace(W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1)) trace(W_(L:1)^top W_(L:1))
    + 2trace(W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) W_(L:1)^top W_(L:1))\
  =&  inner(W_(i-1:1)^top W_(i-1:1) input_1, W_(j-1:1)^top W_(j-1:1) input_1) norm(W_(L:1))^2
    +  2 inner(W_(L:1) W_(j-1:1)^top W_(j-1:1) input_1,  W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1)
$
Summing up the subsubterms, we have
$
  & ex((input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2) dot norm(gradc_2)^2)\
  =&  4 (norm(W_(L:1))^2 + 1)inner(W_(i-1:1)^top W_(i-1:1) input_1, W_(j-1:1)^top W_(j-1:1) input_1)
    +  8 inner(W_(L:1) W_(j-1:1)^top W_(j-1:1) input_1,  W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1).
$
When $i = j$, we have
$
  ex((input_1^top W_(i-1:1)^top W_(i-1:1) input_2)^2 dot norm(gradc_2)^2)
  =&  4 (norm(W_(L:1))^2 + 1) norm(W_(i-1:1)^top W_(i-1:1) input_1)^2
    +  8 norm(W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1)^2
$

= Alignment in $task_1$

We first focus on the alignment between $correlation_1$ and the top eigenvectors of $[W_(L:i:1)]_i$.
This step is important because when involving $task_2$, $[W_(L:i:1)]_i$ will be multiplied again. If $correlation_1$ aligns well when multiplying it for the first time, so will $[W_(L:i:1)]_i correlation_1$ and $[W_(L:i:1)]_i$.

Computing the alignment metric:


= Lemmas

== Weighted Fourth-Order Moments

Putting the inner product in the expected square, we will encounter the high-order (up to 4) moments of Gaussian random matrices, for which we extend the #link("https://en.wikipedia.org/wiki/Isserlis%27_theorem")[Isserlis' theorem]
#lemma("Isserlis's Theorem")[
  If $X_1, dots, X_4$ are for I.I.D. standard Gaussian scalar random variables, then
  $
    ex(X_1 X_2 X_3 X_4) = ex(X_1 X_2) ex(X_3 X_4) + ex(X_1 X_3) ex(X_2 X_4) + ex(X_1 X_4) ex(X_2 X_3).
  $
]
in the following lemma:
#lemma[
  If $X$ are Gaussian random matrices whose elements have variance $sigma^2$, and $A, B, C, D$ are suitably sized matrices, then
  $
    ex(X A X^top B X C X^top)
    =&  sigma^4 (trace(A) trace(C) B + trace(A^top C) B^top + trace(A C) trace(B) I)
  $
]<lemma:moments>
#proof[
  $
    ex(X A C^top B X C X^top)_(i, s)
    =&  ex(sum_(j, k, l) sum_(p,q,r) X_(i, j) A_(j, k) (X^top)_(k, l) B_(l, p) X_(p, q) C_(q, r) (X^top)_(r, s))\
    =&  sum_(j, k, l) sum_(p,q,r) ex( X_(i, j) A_(j, k) X_(l, k) B_(l, p) X_(p, q) C_(q, r) X_(s, r))\
    =&  sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(l, k) X_(p, q) X_(s, r))\
    #hint[Isserlis's Theorem]
    =&    sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(l, k)) dot ex(X_(p, q) X_(s, r))\
      &+  sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(p, q)) dot ex(X_(l, k) X_(s, r))\
      &+  sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(s, r)) dot ex(X_(l, k) X_(p, q) )\
  $
  For the first term to be non-zero, we have $i=l, j=k, p=s, q=r$ and 
  $ 
    sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(l, k)) dot ex(X_(p, q) X_(s, r))
    =&  sigma^4 sum_(j) sum_(q) A_(j, j) B_(i, s) C_(q, q)
    =&  sigma^4 trace(A) trace(C) B_(i, s).
  $
  Similarly, for the second term, we have $i=p, j=q, l=s, k=r$ and
  $
    sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(p, q)) dot ex(X_(l, k) X_(s, r))
    =&  sigma^4 sum_(j, k) A_(j, k) B_(s, i) C_(j, k)
    =&  sigma^4 trace(A^top C) (B^top)_(i, s)
  $
  For the third term, we have $i=s, j=r, l=p, k=q$ and
  $
    sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(s, r)) dot ex(X_(l, k) X_(p, q) )
    =& sigma^2 dot II[i=s] dot sum_(j, k, l) A_(j, k) B_(l, l) C_(k, j) = sigma^2 trace(A C) trace(B) I_(i, s).
  $
  Summing up, we have
  $
    ex(X A C^top B X C X^top)_(i, s)
    =&  sigma^4 (trace(A) trace(C) B + trace(A^top C) B^top + trace(A C) trace(B) I).
  $
]