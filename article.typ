#import "local.typ": *
#set page(width: 30cm, height: 42cm, margin: 1.5cm)
#set heading(numbering: "1.")
#let default_fonts=("Source Han Serif SC", "Source Han Sans SC", )
#show math.equation: set block(breakable: true)

#show link: set text(fill: blue)

#align(center)[
  #set text(size: 18pt)
  天堂有路你不走，地狱无门你自投
]

#let invtop = $-top$
#let inv = $-1$
#let pinv = $dagger$

= Preliminary

- Vectorization: *row* major: $vectorize(A) = [a_(1,1), a_(1, 2), dots, a_(1, m), a_(2, 1), dots, a_(n, m)]$
- Row selection: Given a matrix $A$, let $[A]_i$ denotes the *column* vector corresponding to its $i$-th row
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
The following heuristic metric @roy_effective_2007@yunis_approaching_2024 can measure the difference between the vector's actual projections and the uniform projection over all eigenvectors:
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

== Low-rankness Metric

=== Shannon Entropy

Taking the spectrum as a distribution, we can use the Shannon entropy to measure how low-rank a matrix is:
$
  H(A) := ex(p_x log 1/p_x),
$
where $p_i := sigma_i / (sum_j sigma_j)$

=== Collision Probability/Entropy

Logarithms within expectation is not friendly to matrix multiplications, therefore, we use the collision probability
$
  ex(p: x~p_*, p_x),
$
or equivalently the collision entropy (Rényi entropy with $alpha=2$)
$
  H_2(A) := -log ex(p: x~p_i, p_x)
$

For a real symmetric PSD $A$, it is very convenient to compute:
$
  ex(p_x) = trace(A^2)/trace(A)^2.
$
When $A$ is 1-rank, $ex(p_x) = 1$; When $A$ has a uniform spectrum, $ex(p_x) = 1/d$; When $A$ is $r$-rank with uniform spectrum, $ex(p_x) = 1/r$.
Therefore, we define the effective rank as
$
  erank(A) := 1/ex(p_x).
$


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
  d dot (ex(p: (input_2, y_2)\, C_2,nabla loss_2^top Fisher_1 nabla loss_2)) / (trace(Fisher_1) dot  ex(p: (input_2, y_2)\, C_2, norm(nabla loss_2)^2))
  =&  d dot (ex(correlation_2^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_1 correlation_1^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_2)) / (trace([W_(L:i:1)] correlation_1 correlation_1^top [W_(L:i:1)]_i^top) dot  ex(norm([W_(L:i:1)]_i correlation_2)^2))\
  =&  d dot (ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)) / (norm([W_(L:i:1)] correlation_1)^2 dot  ex(norm([W_(L:i:1)]_i correlation_2)^2))\
$

We assume that the classifier head $C$ is reinitialized when training on $task_2$ such that each element is I.I.D. drawn from $cal(N)(0, sigma^2)$.
We denote standard Gaussian vector by $noise ~ cal(N)(0, I)$. We may indicate independent copies by sub- or super-scripts without explicit declaration.

== Assumptions

Reader is recommanded to read the following subsections first to see where and why these assumptions are needed.


=== $task_2$ is a Regression Task

Softmax-ed cross entropy loss is very tedious to infer about.
Therefore, we use a simpler MSE loss for $task_2$.

#assumption[
  The loss of $task_2$ is MSE, #ie $loss_2(param, input_2, y_2) := 1/2 norm(class_2 - onehot)^2$.
]<assumption:task2_is_regression>
#lemma[
  $gradc_2 = class_2 - onehot = C_2 repr_2 - onehot = C_2 W_(L:1) input_2 - onehot$
]

Be noted that $task_1$ still uses cross entropy loss so that we can still approximate Hessians using Fishers.

=== Random Construction of $task_2$

#assumption[
  $input_2 ~ cal(N)(0, I_(dim input_2))$ and $y_2 ~ U[Ys]$.
]<assumption:task2>

Such assumption can be satisfied in the following less randomized setting:
+ Pick any input-normalized dataset ${(hat(vec(x)), hat(y))}$
+ Randomly re-map the labels
+ Randomly rotate and scale the inputs:
  + Generate a random orthogonal matrix $R$ and a scalar $s ~ cal(N)(0, sigma'^2)$, where $sigma'$ is suitably selected
  + Set $input_2 = s dot R times hat(vec(x))$
Then as long as we only care about the expected alignment of *single* $task_2$ samples, the above setting is equivalent to Gaussian sample assumption.

Such assumption/sample-randomization ensures that $task_2$ is not too adversarial against the alignment, allowing us to avoid the worst cases and focus on the average cases.
This average case tightly sticks to our goal because the random $task_2$ has nothing to do with $task_1$, corresponding to the inter-task alignment's emphasis on the task-irrelevance.

=== Classifier Head is Independent to $task_2$

#assumption[
  The classifier head $C_2$ is independent to $(input_2, y_2)$.
]<assumption:independent_classifier>

This assumption may cover the following cases:
- The classifier head is passed from $task_1$ to $task_2$, if $task_2$ is independent to $task_1$
- The classifier head is reinitialized when training on $task_2$.

We will use a more abstract version of this assumption in the following sections:
#assumption[
  The classifier head $C_2$ is a constant.
]<assumption:constant_classifier>
By using this assumption, we can easily extend the inference to the above assumption by taking expectation over $C_2$.

== $ex(p: (input_2, y_2), correlation_2^top A^top A correlation_2)$

#lemma[
  If $A$ is a suitably-sized square *constant* matrix, then
  $
    ex(p: (input_2, y_2), correlation_2^top A^top A correlation_2) = TODO
  $
]
#proof[
  $
    ex(correlation_2^top A^top A correlation_2)
    =&  trace(ex(A times correlation_2 correlation_2^top times A^top))
    =   trace(A times ex(correlation_2 correlation_2^top) times A^top)
  $
  $
    ex(correlation_2 correlation_2^top)
    =&  ex((gradz_2 kronecker input_2) (gradz_2 kronecker input_2)^top)
    =  ex((gradz_2 kronecker input_2) (gradz_2^top kronecker input_2^top))\
    =&  ex((C_2^top (C_2 W_(L:1) input_2 - onehot) kronecker input_2) ((C_2 W_(L:1) input_2 - onehot)^top C_2 kronecker input_2^top))\
    =&
          ex((C_2^top onehot kronecker input_2) (onehot^top C_2 kronecker input_2)^top)
      +   ex(((underbrace(C_2^top C_2 W_(L:1), =: W) input_2) kronecker input_2) ((C_2 W_(L:1) input_2)^top kronecker input_2^top))\
    =&
          C_2^top ex(p: y_2, onehot  onehot^top)C_2 kronecker ex(p: input_2, (input_2 input_2)^top)
      +   ex((W input_2 input_2^top W^top) kronecker (I_(dim input) input_2 input_2^top I_(dim input)))\
    =&
          (C_2^top C_2)/(sys)  kronecker I_(dim input)
      +   ex((W kronecker I_(dim input)) (input_2 input_2^top kronecker input_2 input_2^top) (W kronecker I_(dim input))^top)\
    =&
          (C_2^top C_2)/(sys) kronecker I_(dim input)
      +   (W kronecker I_(dim input)) times ex(input_2 input_2^top kronecker input_2 input_2^top) times (W kronecker I_(dim input))^top\
    =&
          (C_2^top C_2)/(sys) kronecker I_(dim input)
      +   (W kronecker I_(dim input)) times ex((input_2 kronecker input_2) (input_2 kronecker input_2)^top) times (W kronecker I_(dim input))^top\
    =&
          (C_2^top C_2)/(sys) kronecker I_(dim input)
      +   (W kronecker I_(dim input)) times (vectorize(I_(dim input)) vectorize(I_(dim input))^top + I \
      &quad quad quad quad + (one_(dim input)^top kronecker I_(dim input) kronecker one_(dim input)) hadamard (one_(dim input)^top kronecker I_(dim input) kronecker one_(dim input))^top) times (W kronecker I_(dim input))^top\
  $

  Now we simply the following terms:
  #blue-box[
    #set text(size: 8pt)
    $
      (W kronecker I_(dim input)) times (vectorize(I_(dim input)) vectorize(I_(dim input))^top) times (W kronecker I_(dim input))^top
      =&  ((W kronecker I_(dim input)) vectorize(I_(dim input)))  times ((W kronecker I_(dim input)) vectorize(I_(dim input)))^top\
      #hint[For row-major vectorization, $vectorize(A B C) = (A kronecker C^top) vectorize(B)$]
      =&  vectorize(W I_(dim input) I_(dim input))  times vectorize(W I_(dim input) I_(dim input))^top\
      =&  vectorize(W)  times vectorize(W)^top\
    $
  ][
    $
      (W kronecker I_(dim input)) times I times (W kronecker I_(dim input))^top = (W kronecker I_(dim input)) times (W kronecker I_(dim input))^top
      = (W W^top) kronecker I_(dim input)
    $
  ][
    $
      &(W kronecker I_(dim input)) times ((one_(dim input)^top kronecker I_(dim input) kronecker one_(dim input)) hadamard (one_(dim input)^top kronecker I_(dim input) kronecker one_(dim input))^top) times (W kronecker I_(dim input))^top\
      #hint[找规律]
      =&  [[W]_j [W]_i^top]_(i, j)
    $
    To see this, first set $M := one_(dim input)^top kronecker I_(dim input) kronecker one_(dim input)$ and for every $va, vb in reals^(dim input)$ and every $i, j in [sys]$, compute
    $
      & (unit_i kronecker va)^top (W kronecker I_(dim input)) times (M hadamard M^top) times (W kronecker I_(dim input))^top (unit_j kronecker vb)\
      =& ((unit_i^top W) kronecker (va^top I_(dim input))) times (M hadamard M^top) ((W^top unit_j) kronecker (I_(dim input) vb))\
      =& trace(([W]_i kronecker va)^top times (M hadamard M^top) times ([W]_j kronecker vb))\
      =& trace((M hadamard M^top) times ([W]_j kronecker vb) times ([W]_i kronecker va)^top)\
      #hint[$trace(A^top B) = sum_(i, j) (A hadamard B)_(i, j)$]=&  sum(M hadamard M^top hadamard (([W]_j [W]_i^top) kronecker (vb va^top)))
    $
    Now partition $M, M^top$ and $(([W]_j [W]_i^top) kronecker (vb va^top))$ into blocks of size $dim input times dim input$, and the elements in the $(k, l)$-th block are respectively
    $
      one unit_k^top, unit_l one^top, ([W]_j [W]_i^top)_(k, l) vb va^top,
    $
    and this block only contributes $([W]_j [W]_i^top)_(k, l) (vb va^top)_(l, k) = a_k ([W]_j [W]_i^top)_(k, l) b_l$, and
    $
      (unit_i kronecker va)^top (W kronecker I_(dim input)) times (M hadamard M^top) times (W kronecker I_(dim input))^top (unit_j kronecker vb)
      =&  va^top [W]_j [W]_i^top vb.
    $
    By arbitrariness of $va, vb, i, j$, the previous clamp is proved.
  ]
]

Summing the above 3 terms, we have
$
  ex(correlation_2 correlation_2^top)
  =&  (C_2^top C_2)/(sys) kronecker I_(dim input)
      + vectorize(W)  times vectorize(W)^top + (W W^top) kronecker I_(dim input) +  [[W]_j [W]_i^top]_(i, j),
$
and
$
      ex(correlation_2^top A^top A correlation_2)
  =&  trace(A times ex(correlation_2 correlation_2^top) times A^top)
$


== $ex(p: (input_2, y_2)\, C_2 ,norm([W_(L:i:1)]_i correlation_2)^2)$

In this case, we have $A = [W_(L:i:1)]_i$.

For the first term:
$
  trace([W_(L:i:1)]_i ((C_2^top C_2)/(sys) kronecker I_(dim input)) [W_(L:i:1)]_i^top)
  =&  trace(sum_i W_(L:i:1) ((C_2^top C_2)/(sys) kronecker I_(dim input)) W_(L:i:1)^top)\
  =&  trace(sum_i (W_(L:i+1)^top kronecker W_(i-1:1)) ((C_2^top C_2)/(sys) kronecker I_(dim input)) (W_(L:i+1)^top kronecker W_(i-1:1))^top)\
  =&  trace(sum_i (W_(L:i+1)^top (C_2^top C_2)/sys W_(L:i+1)) kronecker (W_(i-1:1) I_(dim input) W_(i-1:1)^top))\
  =&  1/sys sum_i norm(C_2 W_(L:i+1))^2 dot norm(W_(i-1:1))^2
  =  1/sys sum_i norm((C_2 W_(L:i+1))^top kronecker W_(i-1:1))^2\
  =& 1/sys sum_i norm((W_(L:i+1)^top kronecker W_(i-1:1))(C_2^top kronecker I_(dim input)))^2
  = 1/sys norm([W_(L:i:1)]_i times (C_2^top kronecker I_(dim input)))^2
$

For the second term:
$
  trace([W_(L:i:1)]_i vectorize(W)  times vectorize(W)^top [W_(L:i:1)]_i^top)
  =&  trace(sum_i W_(L:i:1) vectorize(W)  times vectorize(W)^top W_(L:i:1)^top)\
  =&  sum_i norm((W_(L:i+1)^top kronecker W_(i-1:1)) vectorize(W))^2\
  // cancel(stroke: #red, #hint[$vectorize(A B C) = (A kronecker C^top) vectorize(B)$]
  // =&  sum_i norm(vectorize(W_(L:i+1)^top W W_(i-1:1)^top))\
  // =&  sum_i norm(W_(L:i+1)^top C_2^top C_2 W_(L:1) W_(i-1:1)^top)^2.)\
  =&  norm([W_(L:i:1) times vectorize(W)]_i)^2 = norm([W_(L:i:1)]_i times vectorize(W))^2\
  =& norm(vectorize(W)^top times [W_(L:i:1)]_i^top)^2
$

For the third term, it is very similar to the first term after replacing $C_2$ with $W^top$
$
  trace([W_(L:i:1)]_i ((W W^top) kronecker I_(dim input)) [W_(L:i:1)]_i^top)
  =&  sum_i norm(W^top W_(L:i+1))^2 dot norm(W_(i-1:1))^2
  =  sum_i norm(W_(L:1)^top C_2^top C_2 W_(L:i+1))^2 dot norm(W_(i-1:1))^2\
  =&  sum_i norm((W_(L:i+1)^top C_2^top C_2 W_(L:1)) kronecker W_(i-1:1))^2
  =  sum_i norm(W_(L:i:1) times (W kronecker I_(dim input)))^2\
  =&  norm([W_(L:i:1) times (W kronecker I_(dim input))]_i)^2
  =  norm([W_(L:i:1)]_i times (W kronecker I_(dim input)))^2
$

For the last term:
$
  trace([W_(L:i:1)]_i [[W]_j [W]_i^top]_(i, j) [W_(L:i:1)]_i^top)
  =&  trace([[W]_j [W]_i^top]_(i, j) [W_(L:i:1)]_i^top [W_(L:i:1)]_i)\
  =&  trace([[W]_j [W]_i^top]_(i, j) sum_i W_(L:i:1)^top W_(L:i:1))\
  =&  trace([[W]_j [W]_i^top]_(i, j) sum_i (W_(L:i+1) kronecker W_(i-1:1)^top) (W_(L:i+1)^top kronecker W_(i-1:1)))\
  =&  trace([[W]_j [W]_i^top]_(i, j) sum_i (W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1)))\
  =&  sum_(k, l) sum_i (W_(L:i+1) W_(L:i+1)^top)_(k, l) dot trace((W_(i-1:1)^top W_(i-1:1)) [W]_l [W]_k^top)\
  =&  sum_(k, l) sum_i inner([W_(L:i+1)]_k, [W_(L:i+1)]_l) dot [W]_k^top W_(i-1:1)^top W_(i-1:1) [W]_l\
$

== $ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)$

In this case,
$A = correlation_1^top [W_(L:i:1)]^top [W_(L:i:1)]_i = correlation_1^top sum_i W_(L:i:1)^top W_(L:i:1) = correlation_1^top sum_i (W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1))$

For the first term:
$
  trace(A ((C_2^top C_2) / sys kronecker I_(dim input)) A^top)
  =& trace(correlation_1^top sum_i (W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1)) ((C_2^top C_2) / sys kronecker I_(dim input)) sum_i (W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1)) correlation_1) \
  =& trace(correlation_1^top sum_(i, j) ((W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1))) ((C_2^top C_2) / sys kronecker I_(dim input)) ((W_(L:j+1) W_(L:j+1)^top) kronecker (W_(j-1:1)^top W_(j-1:1))) correlation_1) \
  =& sum_(i, j) (gradz_1^top W_(L:i+1) W_(L:i+1)^top (C_2^top C_2) / sys W_(L:j+1) W_(L:j+1)^top gradz_1) (input_1^top W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1) input_1) \
  =& sum_(i, j) trace((gradz_1^top W_(L:i+1) W_(L:i+1)^top (C_2^top C_2) / sys W_(L:j+1) W_(L:j+1)^top gradz_1) (input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)) \
  =& 1/ sys sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) input_1 gradz_1^top W_(L:i+1) W_(L:i+1)^top C_2^top C_2 W_(L:j+1) W_(L:j+1)^top gradz_1 input_1^top W_(j-1:1)^top W_(j-1:1) ) \
  =& 1/ sys trace(sum_i W_(i-1:1)^top W_(i-1:1) input_1 gradz_1^top W_(L:i+1) W_(L:i+1)^top C_2^top sum_j C_2 W_(L:j+1) W_(L:j+1)^top gradz_1 input_1^top W_(j-1:1)^top W_(j-1:1) ) \
  =&  1/sys norm(sum_i C_2 W_(L:i+1) W_(L:i+1)^top gradz_1 input_1^top W_(i-1:1)^top W_(i-1:1))^2
  =  1/sys norm(sum_i (C_2 W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top)^2\
  =&  1/sys norm(sum_i (C_2 W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1))^2
  =   1/sys norm(sum_i (C_2 W_(L:i+1) kronecker W_(i-1:1)^top) times W_(L:i:1) correlation_1)^2\
  =&   1/sys norm(sum_i (W_(L:i+1) kronecker W_(i-1:1)^top) times (C_2^top kronecker I_(dim input)) times W_(L:i:1) correlation_1)^2
  =   1/sys norm((C_2^top kronecker I_(dim input)) times [W_(L:i:1)]_i^top  times [W_(L:i:1)]_i correlation_1)^2\
  =&   1/sys norm((C_2 kronecker I_(dim input))^top times [W_(L:i:1)]_i^top  times [W_(L:i:1)]_i times (C_1 kronecker I_(dim input)) (gradc_1 kronecker input_1))^2
$

For the second term:
$
  trace(A vectorize(W) times vectorize(W)^top A^top)
  =&  trace(correlation_1^top (sum_i (W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1))) vectorize(W) vectorize(W)^top (sum_i (W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1))) correlation_1) \
  =&  trace(correlation_1^top (sum_i ((W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1))) vectorize(W)) (sum_i ((W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1)))vectorize(W))^top correlation_1) \
  #hint[$vectorize(A B C) = (A kronecker C^top) vectorize(B)$]
  =&  norm(correlation_1^top (sum_i vectorize(W_(L:i+1) W_(L:i+1)^top W W_(i-1:1)^top W_(i-1:1)) ))^2
  =  norm(sum_i (gradz_1^top kronecker input_1^top) vectorize(W_(L:i+1) W_(L:i+1)^top C_2^top C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1)))^2 \
  #hint[$vectorize(A B C) = (A kronecker C^top) vectorize(B)$]
  =&  norm(sum_i gradz_1^top W_(L:i+1) W_(L:i+1)^top C_2^top C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1)^2
  =  norm(sum_i trace(C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1 gradz_1^top W_(L:i+1) W_(L:i+1)^top C_2^top ))^2 \
  =&  trace( sum_i C_2 W_(L:i+1) W_(L:i+1)^top gradz_1 input_1^top W_(i-1:1)^top W_(i-1:1) W_(L:1)^top C_2^top)^2
  =  trace( sum_i (C_2 W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1)^top)^2\
  =&  sum(vectorize(I_(sys)) hadamard (
    sum_i (C_2 W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1)
  ))^2\
  =&  (vectorize(I_(sys))^top (
    sum_i (C_2 kronecker C_2 W_(L:1)) W_(L:i:1)^top W_(L:i:1) correlation_1
  ))^2
  =  (vectorize(I_sys)^top
    (C_2 kronecker C_2 W_(L:1)) [W_(L:i:1)]_i^top [W_(L:i:1)]_i  correlation_1
  )^2\
  =&  (((C_2^top kronecker (C_2 W_(L:1))^top) vectorize(I_sys))^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i  correlation_1)^2\
  #hint[$vectorize(A B C) = (A kronecker C^top) vectorize(B)$]
  =&  (vectorize(C_2^top I_sys C_2 W_(L:1) )^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i  correlation_1)^2
  =  norm(vectorize(W)^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i  correlation_1)^2
$

The third term is similar to the first term:
$
  trace(A ((W W^top) kronecker I_(dim input)) A^top)
  =& norm((W^top kronecker I_(dim input))^top times [W_(L:i:1)]_i^top  times [W_(L:i:1)]_i times correlation_1)^2
$

For the last term:
$
  trace(A [[W]_j [W]_i^top]_(i, j) A^top)
  =&  trace(correlation_1^top sum_i (W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1)) [[W]_j [W]_i^top]_(i, j) sum_i (W_(L:i+1) W_(L:i+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1)) correlation_1) \
  =&  sum_(i, j) trace([[W]_l [W]_k]_(k, l)^top ((W_(L:i+1) W_(L:i+1)^top gradz_1 gradz_1^top W_(L:j+1) W_(L:j+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1))))\
  =&  sum_(i, j) sum([[W]_l [W]_k^top]_(k, l) hadamard  ((W_(L:i+1) W_(L:i+1)^top gradz_1 gradz_1^top W_(L:j+1) W_(L:j+1)^top) kronecker (W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1))))\
  =&  sum_(i, j) sum_(k, l)  sum([W]_l [W]_k^top hadamard ((W_(L:i+1) W_(L:i+1)^top gradz_1 gradz_1^top W_(L:j+1) W_(L:j+1)^top)_(k, l) dot (W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1))))\
  =&  sum_(i, j) sum_(k, l)  (W_(L:i+1) W_(L:i+1)^top gradz_1 gradz_1^top W_(L:j+1) W_(L:j+1)^top)_(k, l) sum([W]_l [W]_k^top hadamard (W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1)))\
  =&  sum_(i, j) sum_(k, l)  (W_(L:i+1) W_(L:i+1)^top gradz_1 gradz_1^top W_(L:j+1) W_(L:j+1)^top)_(k, l) trace([W]_k [W]_l^top (W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1)))\
  =&  sum_(i, j) sum_(k, l)  (W_(L:i+1) W_(L:i+1)^top gradz_1 gradz_1^top W_(L:j+1) W_(L:j+1)^top)_(k, l) ( [W]_l^top W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) [W]_k)\
  =&  sum_(i, j) trace(W_(L:i+1) W_(L:i+1)^top gradz_1 gradz_1^top W_(L:j+1) W_(L:j+1)^top W W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) W^top)\
  =&  sum_(i, j) trace(W_(L:i+1) W_(L:i+1)^top gradz_1 (gradz_1^top W_(L:j+1) W_(L:j+1)^top W W_(i-1:1)^top W_(i-1:1) input_1) input_1^top W_(j-1:1)^top W_(j-1:1) W^top)\
  =&  sum_(i, j) trace(W_(L:i+1) W_(L:i+1)^top gradz_1 (input_1^top W_(i-1:1)^top W_(i-1:1) W^top W_(L:j+1) W_(L:j+1)^top gradz_1) input_1^top W_(j-1:1)^top W_(j-1:1) W^top)\
  =&  trace((sum_i W_(L:i+1) W_(L:i+1)^top gradz_1 input_1^top W_(i-1:1)^top W_(i-1:1) W^top)  (sum_i W_(L:i+1) W_(L:i+1)^top gradz_1 input_1^top W_(i-1:1)^top W_(i-1:1) W^top))\
  =&  trace((sum_i (W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top) W^top (sum_i (W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top) W^top)\
  =&  trace(W^top (sum_i (W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top) W^top (sum_i (W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top) )\
  =&  sum((sum_i (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top)^top hadamard (sum_i (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top))\
  =&  sum(vectorize((sum_i (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top)^top) hadamard vectorize(sum_i (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)^top))\
  =&  sum(vectorize(sum_i (W^top W_(L:i+1) W_(L:i+1)^top gradz_1)^top kronecker (W_(i-1:1)^top W_(i-1:1) input_1)) hadamard vectorize(sum_i (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)))\
  =&  sum(vectorize(sum_i (W_(i-1:1)^top W_(i-1:1) input_1) kronecker (W^top W_(L:i+1) W_(L:i+1)^top gradz_1)^top ) hadamard vectorize(sum_i (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)))\
  =&  sum(vectorize(sum_i (W_(i-1:1)^top W_(i-1:1) input_1) kronecker (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) ) hadamard vectorize(sum_i (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1)))\
  =&  sum(vectorize(sum_i (W_(i-1:1)^top W_(i-1:1) input_1) kronecker (W^top W_(L:i+1) W_(L:i+1)^top gradz_1) ) hadamard vectorize(sum_i (W^top kronecker I_(dim input)) times W_(L:i:1)^top times W_(L:i:1) correlation_1))\
$

= Alignment in $task_1$

We first focus on the alignment between $correlation_1$ and the top eigenvectors of $[W_(L:i:1)]_i$.
This step is important because when involving $task_2$, $[W_(L:i:1)]_i$ will be multiplied again. If $correlation_1$ aligns well when multiplying it for the first time, so will $[W_(L:i:1)]_i correlation_1$ and $[W_(L:i:1)]_i$.

For the $i$-th layer, the $L_2$-regularized loss is
$
  regularized_1 := lambda/2 dot norm(W_i)^2 + 1/L dot Loss_1,
$
whose (unflatten) gradient is
$
  grad_(W_i) regularized_1 = lambda dot W_i + 1/L dot W_(C:i+1)^top ex(gradc_1 input_1^top) W_(i-1:1)^top.
$
Assume this gradient is closer to $0$, #ie $norm(grad_(W_i) regularized_1)^2 <= epsilon^2_i$.

For $i in [L-1]$, list the above equations at $i$ and $i+1$, and multiplying by $W_i^top$ and $W_(i+1)^top$ leads to
$
  grad_(W_i) regularized_1 W_i^top =& lambda dot W_i W_i^top + 1/L dot W_(C:i+1)^top ex(gradc_1 input_1^top) W_(i:1)^top,\
  W_(i+1)^top grad_(W_(i+1)) regularized_1 =& lambda dot W_(i+1)^top W_(i+1) + 1/L dot W_(C:i+1)^top ex(gradc_1 input_1^top) W_(i:1)^top,
$
implying the following balance condition:
$
  W_i W_i^top - 1/lambda dot grad_(W_i) regularized_1 W_i^top = W_(i+1)^top W_(i+1) - 1/lambda dot W_(i+1)^top grad_(W_(i+1)) regularized_1
$


== Perfect Local Minimum

If $param$ is a local minimum, then $grad_(W_i) regularized_1 = vec(0)$ and
$
  W_i W_i^top = W_(i+1)^top W_(i+1),
$
implying that weight matrices have the same singular values and adjacent layers have the same singular vectors, #ie there exist $ {U_i}_(i=1)^L, {V_i}_(i=1)^L$ and diagonal non-negative matrix $Sigma in reals^(rank C W_(L:1) times rank C W_(L:1))$
$
  W_i = U_i mat(Sigma, 0; 0, 0) V_i^top,
$
and
$
  U_(i) = V_(i+1).
$
Let $U'_i, V'_i$ be the sub-matrix of the top $rank C W_(L:1)$ vectors, #ie $U_i = mat(U'_i, dots), V_i = mat(V'_i, dots)$.

#TODO[
  Remove the assumption of perfect local minimum
]

As a result,
$
  W_(i:1)^top W_(i:1) =& V_1 mat(Sigma^(2i), 0; 0,0) V_1^top = V'_1 Sigma^(2i) V'_1^top,\
  W_(L:i) W_(L:i)^top =& U_L mat(Sigma^(2(L-i+1)), 0;0,0) U_L^top = U'_L Sigma^(2(L-i+1)) U'_L^top,\
  C W_(L:1) = &U_C mat(Sigma^L, 0; 0,0) V_1^top = U'_C Sigma^L V'_1^top,
$

Since $param$ is a local minimum of $regularized_1$ and there exists  a differentiable map from $Sigma$ to $param$ given ${U_i}_i, {V_i}_i$,  after the following reparameterization
$
  regularized_1
  =& lambda/2 dot sum_(l=1)^C norm(W_l)^2 + ex(p: (input_1, y_1) ~ task_1, ell(C W_(L:1), input_1, y_1))\
  =& lambda/2 dot sum_(l=1)^C sum_i sigma_i^2 + ex(p: (input_1, y_1) ~ task_1, ell(sum_i vu_(C, i) sigma_i^(L+1) vv_(1, i)^top, input_1, y_1))\
  =& (lambda (L+1))/2 dot sum_i sigma_i^2 + ex(p: (input_1, y_1) ~ task_1, ell(sum_i vu_(C, i) sigma_i^(L+1) vv_(1, i)^top input_1, y_1))\
$
$Sigma$ is also a local minimum of $regularized_1$.
As a result,
$
  grad_(sigma_i) regularized_1
  =&  lambda (L+1) sigma_i + ex(inner(vu_(C, i), gradc_1) inner(vv_(1, i), input_1)) dot (L+1) dot sigma_i^(L) = 0,
$
which implies either $sigma_i = 0$ or
$
  sigma_i = root(L-1, - lambda / ex(inner(vu_(C, i), gradc_1) inner(vv_(1, i), input_1))).
$
#TODO[
  奇怪的边际条件，以及为什么 $lambda$ 越大、$abs(sigma_i)$ 也越大
]
Since singular values cannot be negative or complex, for $sigma_i != 0$, there is $ex(inner(vu_(C, i), gradc_1) inner(v_(1, i), input_1)) < 0$.

= Bounding by term

Since $forall a,b,c,d > 0, a/b > t and c / d > t => (a + c) / (b + d) > t$, we only need to bound the alignment of each term.

== First term

We need to bound

$
  (norm([W_(C:i:1)]_i^top [W_(C:i:1)]_i (gradc_1 kronecker input_1))^2) / (norm([W_(C:i:1)]_i (gradc_1 kronecker input_1))^2 dot norm([W_(C:i:1)]_i)^2)
  =& (norm(sum_i W_(C:i:1)^top W_(C:i:1) (gradc_1 kronecker input_1))^2) / (trace((gradc_1 kronecker input_1)^top (sum_i W_(C:i:1)^top W_(C:i:1)) (gradc_1 kronecker input_1)) dot trace(sum_i W_(C:i:1)^top W_(C:i:1)))\
  =& (norm(sum_i (W_(C:i+1) W_(C:i+1)^top gradc_1) kronecker (W_(i-1:1)^top W_(i-1:1) input_1))^2) / (sum_i (gradc_1^top W_(C:i+1) W_(C:i+1)^top gradc_1) (input_1^top W_(i-1:1)^top W_(i-1:1) input) dot sum_i trace(W_(C:i+1) W_(C:i+1)^top) trace(W_(i-1:1)^top W_(i-1:1)))\
  =& (sum_(i, j) (gradc_1^top W_(C:j+1) W_(C:j+1)^top W_(C:i+1) W_(C:i+1)^top gradc_1) dot (input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)) / (sum_i (gradc_1^top W_(C:i+1) W_(C:i+1)^top gradc_1) (input_1^top W_(i-1:1)^top W_(i-1:1) input) dot sum_i trace(W_(C:i+1) W_(C:i+1)^top) trace(W_(i-1:1)^top W_(i-1:1)))\
  =& (sum_(i, j) (gradc_1^top W_(C:j+1) W_(C:j+1)^top W_(C:i+1) W_(C:i+1)^top gradc_1) dot (input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)) / (sum_(i, j) (gradc_1^top W_(C:i+1) W_(C:i+1)^top gradc_1) (input_1^top W_(i-1:1)^top W_(i-1:1) input) trace(W_(C:j+1) W_(C:j+1)^top) trace(W_(j-1:1)^top W_(j-1:1)))\
$

Since products of *symmetric* PSD matrices are still (possibly non-symmetric) PSD, every term in the numerator is positive, and
$
  (norm([W_(C:i:1)]_i^top [W_(C:i:1)]_i (gradc_1 kronecker input_1))^2) / (norm([W_(C:i:1)]_i (gradc_1 kronecker input_1))^2 dot norm([W_(C:i:1)]_i)^2)
  =& (sum_(i, j) (gradc_1^top W_(C:j+1) W_(C:j+1)^top W_(C:i+1) W_(C:i+1)^top gradc_1) dot (input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)) / (sum_(i, j) (gradc_1^top W_(C:i+1) W_(C:i+1)^top gradc_1) (input_1^top W_(i-1:1)^top W_(i-1:1) input_1) trace(W_(C:j+1) W_(C:j+1)^top) trace(W_(j-1:1)^top W_(j-1:1)))\
  >=& min_(i, j)  ((gradc_1^top W_(C:j+1) W_(C:j+1)^top W_(C:i+1) W_(C:i+1)^top gradc_1) dot (input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)) / ((gradc_1^top W_(C:i+1) W_(C:i+1)^top gradc_1) (input_1^top W_(i-1:1)^top W_(i-1:1) input_1) trace(W_(C:j+1) W_(C:j+1)^top) trace(W_(j-1:1)^top W_(j-1:1)))\
  =& min_(i, j)  ((gradc_1^top U_C mat(Sigma^(2(L-j+1 + L-i+1)), 0; 0, 0) U_C^top gradc_1) dot (input_1^top V_1 mat(Sigma^(2(i+j-2)), 0; 0, 0) V_1^top input_1)) / ((gradc_1^top U_C mat(Sigma^(2(L-i+1)), 0; 0,0) U_C^top  gradc_1) (input_1^top V_1 mat(Sigma^(2(i-1)), 0; 0, 0) V_1^top input_1) trace(Sigma^(2(L-j+1))) trace(Sigma^(2(j-1))))\
  =& min_(i, j)  ((gradc_1^top U'_C Sigma^(2(L-j+1 + L-i+1)) U'_C^top gradc_1) dot (input_1^top V'_1 Sigma^(2(i+j-2)) V'_1^top input_1)) / ((gradc_1^top U'_C Sigma^(2(L-i+1)) U'_C^top  gradc_1) (input_1^top V'_1 Sigma^(2(i-1)) V'_1^top input_1) trace(Sigma^(2(L-j+1))) trace(Sigma^(2(j-1))))\
$



#include "lemmas.typ"


= Pure MSE

#assumption[
  Both tasks are trained using MSE losses $loss(param, X, Y) = 1/2 norm(W_(L:1) X - Y)^2$.
]

As a result, we can use the training dynamic from @yaras_law_2023 for MSE-trained DLNs.

Under MSE loss, the gradient is
$
  grad_(W_l) loss = W_(L:l+1)^top W_(L:1) X X^top W_(l-1:1)^top - W_(L:l+1)^top Y X^top W_(l-1:1)^top.
$

== Hessian trace

Explicit form of Hessian will be a 4-D tensor, which can be very complicated. We use Hutchinson trace estimation: given any random vector $r$ such that $ex(r r^top) = I$, one has $trace(A) = ex(r^top A r)$. We can then postpone taking the second derivative after an inner product:
$
  trace(H)
  =& ex(r^top (partial nabla_(param^top) l)/(partial param) r)
  =&  ex(r^top (partial nabla_(param^top) l  times r)/(partial param))
  =&  ex(r^top (partial inner(nabla_(param^top) l, r))/(partial param)).
$
Taking derivatives of a scalar inner product will be much easier.

Following this outline, let $r = {R_i}_{i=1}^L$ be a set of random matrices where all entries are mutually independent, centered and has variance $1$. With such construction, we have $ex(r r^top) = I$. First compute the inner product:
$
  inner(nabla_(param^top) loss, r)
  =& sum_i inner(grad_(W_i) loss, R_i)
  =  sum_i trace(R_i^top grad_(W_i) loss )\
  =&  sum_i (trace(R_i^top W_(L:i+1)^top W_(L:1) X X^top W_(i-1:1)^top) - trace(R_i^top W_(L:i+1)^top Y X^top W_(i-1:1)^top ))\
  =&  sum_i (trace( W_(L:1)  X X^top (W_(L:i+1) R_i W_(i-1:1))^top) - trace(R_i^top W_(L:i+1)^top Y X^top W_(i-1:1)^top )).
$
Then take derivatives of the inner product:
$
  dd inner(nabla_(param^top) loss, r) = trace(((partial inner(nabla_(param^top) l, r))/(partial param))^top dd W_(l))
  =& sum_i (dd trace(W_(L:1)  X X^top (W_(L:i+1) R_i W_(i-1:1))^top) - dd trace(R_i^top W_(L:i+1)^top Y X^top W_(i-1:1)^top ))\
  =& sum_i trace( (dd W_(L:1))  X X^top (W_(L:i+1) R_i W_(i-1:1))^top) + sum_i (trace( W_(L:1)  X X^top dd (W_(L:i+1) R_i W_(i-1:1))^top)  - dd trace(R_i^top W_(L:i+1)^top Y X^top W_(i-1:1)^top ))\
  =& trace( W_(L:l+1) dd W_l W_(l+1:1)  X X^top (sum_i W_(L:i+1) R_i W_(i-1:1))^top)
    + sum_(i ) trace( (W_(L:1)  X - Y) X^top dd (W_(L:i+1) R_i W_(i-1:1))^top)\
$

We do not expand the terms, but directly replace $dd W_(l)$ with $R_l$：
$
  trace(H)
  =&  ex(((partial inner(nabla_(param^top) l, r))/(partial param))^top r^top)
  =  ex(sum_l trace(((partial inner(nabla_(param^top) l, r))/(partial param))^top R_l))\
  =& sum_l ex(trace( W_(L:l+1) R_l W_(l+1:1)  X X^top (sum_i W_(L:i+1) R_i W_(i-1:1))^top)
    + sum_(i ) trace( (W_(L:1)  X - Y) X^top dd (W_(L:i+1) R_i W_(i-1:1))^top) |_(dd W_l = R_l))\
  =& sum_l sum_i ex(trace( W_(L:l+1) R_l W_(l+1:1)  X X^top ( W_(L:i+1) R_i W_(i-1:1))^top)
    + trace( (W_(L:1)  X - Y) X^top dd (W_(L:i+1) R_i W_(i-1:1))^top) |_(dd W_l = R_l))\
  =& sum_l ex(trace( W_(L:l+1) R_l W_(l+1:1)  X X^top ( W_(L:l+1) R_l W_(l-1:1))^top) + trace( (W_(L:1)  X - Y) X^top dd (W_(L:l+1) R_l W_(l-1:1))^top) |_(dd W_l = R_l))\
  =& sum_l ex(trace( W_(L:l+1) R_l W_(l+1:1)  X X^top ( W_(L:l+1) R_l W_(l-1:1))^top))\
  =& sum_l ex(norm(W_(L:l+1) R_l W_(l+1:1)  X)^2)
$

== Product with Gradients


After setting $Phi = Y X^top$, then the gradient can be simplified as
$
  grad_(W_l) loss = W_(L:l+1)^top (W_(L:1) X X^top - Phi) W_(l-1:1)^top.
$


Let $G^2_l := W_(L:l+1)^top (W_(L:1) X_2 X_2^top - Phi_2) W_(l-1:1)^top$ be the gradient of at the *start* of the second task. Replacing $R_i$ with $G^2_i$ of the previous subsection leads to
$
  (g_2^top H g_2)
  =& norm(sum_i W_(L:i+1) G^2_i W_(i-1:1) X_1)^2 + 2 sum_(i < j) trace((W_(L:1) X_1 X_1^top - Phi_1) times (W_(L:1)[W_i/G^2_i, W_j / G^2_j]))
$

=== Simplifying $norm(sum_i W_(L:i+1) G^2_i W_(i-1:1) X_1)^2$

$
  norm(sum_i W_(L:i+1) G^2_i W_(i-1:1) X_1)^2
  =& norm(sum_i W_(L:i+1) W_(L:i+1)^top (W_(L:1) X_2 X_2^top - Phi_2) W_(i-1:1)^top W_(i-1:1) X_1)^2
$


#assumption("Random Domain Shift")[
  Assume $(X_2, Y_2)$ is chosen randomly according to some distribution.
]
$
  ex(p: (X_2, Y_2), norm(sum_i W_(L:i+1) G^2_i W_(i-1:1) X_1)^2)
  =& ex(p:(X_2, Y_2), norm(sum_i W_(L:i+1) W_(L:i+1)^top (W_(L:1) X_2 X_2^top - Phi_2) W_(i-1:1)^top W_(i-1:1) X_1)^2)\
  =& ex(p: (X_2, Y_2), norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^2)
    + ex(p: (X_2, Y_2), norm(sum_i W_(L:i+1) W_(L:i+1)^top Phi_2 W_(i-1:1)^top W_(i-1:1) X_1)^2)\
    &- 2 dot ex(p: (X_2, Y_2), (sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^top (sum_i W_(L:i+1) W_(L:i+1)^top Y X_2^top W_(i-1:1)^top W_(i-1:1) X_1))\
$
#assumption[
  Assume $X_2$ is centered, #ie given $Y_2$, $distribution(X_2 mid Y_2) = distribution(-X_2 mid Y_2)$.
]

Since the cross term has an odd number of $X_2$ as factors, it is $0$ after taking expectation. As a result, we have
$
  ex(p: (X_2, Y_2), norm(sum_i W_(L:i+1) G^2_i W_(i-1:1) X_1)^2)
  =& ex(p: (X_2, Y_2), norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^2)
    + ex(p: (X_2, Y_2), norm(sum_i W_(L:i+1) W_(L:i+1)^top Phi_2 W_(i-1:1)^top W_(i-1:1) X_1)^2)\
$

#assumption[
  Assume as in @yaras_law_2023 that $X X^top = I$.
]<assumption:whitened_data>
$
  ex(p: S, norm(sum_i W_(L:i+1) G^2_i W_(i-1:1))^2)
  =& norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) W_(i-1:1)^top W_(i-1:1))^2
    + ex(p: S, norm(sum_i W_(L:i+1) W_(L:i+1)^top Phi S^top W_(i-1:1)^top W_(i-1:1))^2)
$

$
  ex(p: S, norm(sum_i W_(L:i+1) W_(L:i+1)^top Phi S^top W_(i-1:1)^top W_(i-1:1))^2)
  =&  ex(p: S, sum_(i, j) trace(W_(L:i+1) W_(L:i+1)^top Phi S^top W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1) S Phi^top W_(L:j+1) W_(L:j+1)^top))\
  =&   sum_(i, j) trace(W_(L:i+1) W_(L:i+1)^top Phi ex(p: S,S^top W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1) S) Phi^top W_(L:j+1) W_(L:j+1)^top)\
$

Now focus on $ex(p: S, S^top A S)$:
$
  ex(p: S, S^top A S)_(i, j)
  =&  ex(p: S, sum_(k, l) (S^top)_(i, k) A_(k, l) S_(l, j))
  =  ex(p: S, sum_(k, l) S_(k, i) A_(k, l) S_(l, j))
$
#assumption[
  Assume $S$ is generated as follows: first generate a random orthogonal matrix $S_0$, then samples $s_i in {+1, -1}$ and finally set $S = S_0 "Diag"(s)$.
]
As a result, given $S_(l, j)$, the sign of $S_(k, i)$ is independent if $i != j$ and $ex(S_(k, i) mid S_(l, j)) = 0$. As a result, $ex(p: S, S^top A S)$ is diagonal, whose diagonal entries are
$
  ex(p: S, S^top A S)_(i, i)
  =&  ex(p: S, sum_(k, l) S_(k, i) A_(k, l) S_(l, i))
  = ex(p: S, S_(dot, i)^top A S_(dot, i))\
  =& trace(A times ex(S_(dot, i) S_(dot, i)^top)) = trace(A times variance(S_(dot, i))).
$

#assumption[
  Assume $S_0$ is generated uniformly. Then, $S_(dot, i) = s_i dot (S_0)_(dot, i)$ distributes uniformly on the unit sphere, and $variance(S_(dot, i)) = 1/(dim input) dot I$.
]
As a result, we have
$
  ex(p: S, S^top A S)_(i, i) =& trace(A) / (dim input),\
  ex(p: S, S^top A S) =& trace(A) / (dim input) I,\
  ex(p: S, norm(sum_i W_(L:i+1) W_(L:i+1)^top Phi S^top W_(i-1:1)^top W_(i-1:1))^2)
  =&   sum_(i, j) trace(W_(L:i+1) W_(L:i+1)^top Phi ex(p: S,S^top W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1) S) Phi^top W_(L:j+1) W_(L:j+1)^top),\
  =&   sum_(i, j) trace(W_(L:i+1) W_(L:i+1)^top Phi trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) / (dim input) I Phi^top W_(L:j+1) W_(L:j+1)^top),\
  =&   1 / (dim input) sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) dot trace(W_(L:i+1) W_(L:i+1)^top Phi  Phi^top W_(L:j+1) W_(L:j+1)^top),\
  =&   1 / (dim input) sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) dot trace(W_(L:i+1) W_(L:i+1)^top Phi  Phi^top W_(L:j+1) W_(L:j+1)^top),\
  ex(p: S, norm(sum_i W_(L:i+1) G^2_i W_(i-1:1))^2)
  =& norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) W_(i-1:1)^top W_(i-1:1))^2
    + 1 / (dim input) sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) dot trace(W_(L:i+1) W_(L:i+1)^top Phi  Phi^top W_(L:j+1) W_(L:j+1)^top)
$

== Effective Rank of $H$

#assumption[
  Assume the empirical loss is extremely close to zero. As a result, $norm(W_(L:1)X - Y)^2 = norm((W_(L:1) - Phi)X)^2 = norm(W_(L:1) - Phi)^2 approx 0$.
]<assumption:interpolation>

TODO: After some computation, we have
$
  trace(H H)
  =& sum_(i, j) trace(W_(i-1:1) W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top) dot trace(W_(L:j+1)^top W_(L:i+1) W_(L:i+1)^top W_(L:j+1))\
  =& sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1) ) dot trace(W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top).
$

As a result,
$
  1/erank(H) = ex(p_x)[H] = (sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1) ) dot trace(W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top)) / trace(H)^2.
$


== Alignment

Under @assumption:whitened_data, we have
$
  trace(H) = sum_l ex(norm(W_(L:l+1) R_l W_(l-1:1))^2) = sum_l norm(W_(L:l+1))^2 dot norm(W_(l-1:1))^2.
$

The expected norm of the new-task gradient is
$
  norm(g_2^2)
  =& ex(sum_i norm(G^2_i)^2)\
  =& ex(sum_i norm(W_(L:i+1) (W_(L:1) X_2 X_2^top - Phi_2) W_(i-1:1)^top)^2)\
$

Under @assumption:interpolation, we have
$
  g_2^top H g_2
  approx& norm(sum_i W_(L:i+1) G^2_i W_(i-1:1))^2
  >=& 1 / (dim input) sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) dot trace(W_(L:i+1) W_(L:i+1)^top Phi  Phi^top W_(L:j+1) W_(L:j+1)^top).
$

#let tildeW = $tilde(W)$
#let tildePhi = $tilde(Phi)$
Now take all assumptions from @yaras_law_2023, we have
$
  W_(i) = U_i mat(tildeW_i, 0; 0, rho_i I_m) V_i^top,
$
where $m = d - 2r$ with $r$ being the rank of $Phi$, $U_i$ and $V_i$ are orthogonal such that $V_i = U_(i-1)$, $rho_i <= rho = epsilon (1 - eta lambda)^T$ and $V_1$ spans the null space of $Phi$, i.e.,
$
  Phi = U_Phi mat(tildePhi, 0; 0, 0) V_1^top,
$


#assumption[
  Assume the correlation in training data is uniform, i.e. $norm(tildePhi tildePhi^top - I)_* = delta$.
]

Therefore, we have
$

  g_2^top H g_2
  gt.approx & 1 / (dim input) sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) dot trace(tildeW_(L:i+1) tildeW_(L:i+1)^top tildePhi  tildePhi^top tildeW_(L:j+1) tildeW_(L:j+1)^top)\
  >= & 1 / (dim input) sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) dot (1 - epsilon) trace(tildeW_(L:i+1) tildeW_(L:i+1)^top tildeW_(L:j+1) tildeW_(L:j+1)^top)\
  >= & (1 - delta) / (dim input) sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1))  dot (trace(tildeW_(L:i+1) tildeW_(L:i+1)^top tildeW_(L:j+1) tildeW_(L:j+1)^top) + II[i < L or j < L](m dot rho_(L:i+1)^2 dot rho_(L:j+1)^2 - m dot rho_(L:i+1)^2 dot rho_(L:j+1)^2))\
  = & (1 - delta) / (dim input) (sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1))  dot (trace(tildeW_(L:i+1) tildeW_(L:i+1)^top tildeW_(L:j+1) tildeW_(L:j+1)^top) + II[i < L or j < L] dot m dot rho_(L:i+1)^2 dot rho_(L:j+1)^2) - o(L^2 epsilon (1 - eta lambda)^T))\
  = & (1 - delta) / (dim input) (sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1))  dot trace(W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top) - o(L^2 epsilon (1 - eta lambda)^T))\
$

Therefore, we have
$
  a(H, g_2)
  =&  (dim param) dot (g_2^top H g^2) / trace(H)\
  gt.approx & (1 - delta) dot (dim param) / (dim input) (sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) dot trace(W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top) - o(L^2 epsilon (1 - eta lambda)^T)) / trace(H)\
  =& (1-delta) dot (dim param) / (dim input) dot trace(H) dot (sum_(i, j) trace(W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1)) dot trace(W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top) - o(L^2 epsilon (1 - eta lambda)^T)) / trace(H)^2\
  =& (1 - delta) (dim param) / (dim input) dot trace(H) dot (1/erank(H) - o(L^2 epsilon (1 - eta lambda)^T \/ trace(H)^2) )\
$

== Refined Alignment Bound

Experiments show that the ignored component in $g_2^top H g_2$ is in fact the main term.


Now we re-bound the alignment:

$

  a
  :=& dim param dot ex(g_2^top H g_2) / (trace(H) dot ex(norm(g_2)^2))\
  approx& dim param dot ex(norm(sum_i W_(L:i+1) G^2_i W_(i-1:1) X_1)^2) / (sum_(i) norm(W_(L:i+1))^2 dot norm(W_(i-1:1) X_1)^2 dot ex(sum_i norm(G^2_i)^2)) \
  =& dim param dot ex(norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^2 + norm(sum_i W_(L:i+1) W_(L:i+1)^top Phi_2 W_(i-1:1)^top W_(i-1:1) X_1)^2) / (sum_(i) norm(W_(L:i+1))^2 dot norm(W_(i-1:1) X_1)^2 dot ex(sum_i norm(W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top)^2 + sum_i norm(W_(L:i+1)^top Phi_2 W_(i-1:1)^top)^2)) \
$

This value is complicated and difficult to analyze. We try the following fact $(p_1 + p_2) / (q_1 + q_2) >= min(p_1/q_1, p_2 / q_2)$ for $p_1, p_2 >= 0$ and $q_1, q_2 > 0$ to obtain
$
  a >= dim param dot min(ex(norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^2) / (sum_(i) norm(W_(L:i+1))^2 dot norm(W_(i-1:1) X_1)^2 dot ex(sum_i norm(W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top)^2)), ex(norm(sum_i W_(L:i+1) W_(L:i+1)^top Phi_2 W_(i-1:1)^top W_(i-1:1) X_1)^2) / (sum_(i) norm(W_(L:i+1))^2 dot norm(W_(i-1:1) X_1)^2 dot ex(sum_i norm(W_(L:i+1)^top Phi_2 W_(i-1:1)^top)^2)))
$
Interestingly, the first entries is irrelevant to the target $Y$ and we call it the target-agnostic part. The second entry is the target-dependent part.
From experiments we know the target-agnostic part can be reasonably large but the -dependent one is not necessarily large. Nevertheless, we still continue and focus on the -agnostic part. Hopefully it leads to some basic understanding and technique to play with such complicated regroup-and-compare structure.

=== The Target-Agnostic Part

#let agnosticPart = $a_"ag"$

Now we focus on
$
  agnosticPart := ex(norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^2) / (sum_(i) norm(W_(L:i+1))^2 dot norm(W_(i-1:1) X_1)^2 dot ex(sum_i norm(W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top)^2))
$

It is still difficult to analyze.
Intuitively, we hope the result can be related to the rank of the weights or the Hessian. Therefore, we try to figure out how this value is related to ranks.
The connection is seemingly very vague and we need some concrete example to illustrate the connection.
The relationship between the old and new data $X_2, X_1$ is very annoying and thus the example must somehow get rid of the new and old task. Fortunately, this can be done by assuming $X_1$ and $X_2$ are both close to being orthogonal:

#example(title: [Example (Whitened Data)])[
  Assume $X_1, X_2$ are whitened: $X_1 X_1^top = X_2 X_2^top = I$.
  As a result, we have
  $
    agnosticPart
    =&  norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) W_(i-1:1)^top W_(i-1:1))^2 / (sum_(i) norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2 dot sum_i norm(W_(L:i+1)^top W_(L:1)  W_(i-1:1)^top)^2)
  $


  Now we test the effects of rank by conducting "theoretical experiments":
  #grid(columns: (1fr, 1fr), inset: 4pt)[
    *Low-Rank Case*

    Assume the weights all have rank 1 and the singular vectors are somehow aligned. Specifically, we assume $W_i = W = e_1 e_1^top$.

    We have $W W = e_1 e_1^top e_1 e_1^top = e_1 e_1^top = W$
  ][
    *Full-Rank Case*

    Assume the weights all have full rank. Specifically, we assume $W_i = I$.

    We have $W W = I = W$.
  ]

  In both cases, we have $W W = W$ and thus
  $
    agnosticPart
    =& norm(sum_i W)^2 / (sum_(i) norm(W)^2 dot norm(W)^2 dot sum_i norm(W)^2)
    = norm(L W)^2 / (L dot norm(W)^2 dot norm(W)^2 dot L dot norm(W)^2)
    =  1/ norm(W)^4
  $

  #grid(columns: (1fr, 1fr), inset: 4pt)[
    Since $norm(W)^2 = 1$, we have $agnosticPart = 1$.

  ][
    Since $norm(W)^2 = norm(I)^2 = dim input$, we have $agnosticPart = 1 / (dim^2 input)$.
  ]

  Therefore, the rank has significant impact on the target-agnostic alignment.
]

#example(title: [Example (Inter-Layer Alignment v.s. Rank)])[
  Again assume $X X^top = I$.
  Also assume DLN has only 2 square layers, and the alignment becomes
  $
    agnosticPart
    =& norm(W_2 W_2^top W_2 W_1 + W_2 W_1 W_1^top W_1)^2 / ((norm(I)^2 dot norm(W_1)^2 + norm(W_2)^2 dot norm(I)^2) dot (norm(W_2^top W_2 W_1)^2 + norm(W_2 W_1 W_1^top)^2))\
    =& 1/(dim input) dot norm(Sigma_2^3 V_2^top U_1 Sigma_1 + Sigma_2 V_2^top U_1 Sigma_1^3)^2 / ((norm(Sigma_1)^2 + norm(Sigma_2)^2) dot (norm(Sigma_2^2 V_2^top U_1 Sigma_1)^2 + norm(Sigma_2 V_2^top U_1 Sigma_1^2)^2)),
  $
  which is related to the inter-layer alignment characterized by $S = V_2^top U_1$ that is orthogonal.

  We wonder whether we can develop an alignment-agnostic (worst case alignment) bound by taking the minimum of the alignment over all orthogonal $S$.
  We run the following Mathematica "experiment" for the 2-dimension wide case (to ease parameterizing $S$):
  ```mathematica
  Manipulate[FNorm2 = Function[A, Tr[A . Transpose[A]]];
    Sigma1 = DiagonalMatrix[{r, 0.1}]; Sigma2 = DiagonalMatrix[{r, 0.1}];
    ratio =
      Function[t,
      FNorm2[
        Sigma2 . Sigma2 . Sigma2 . S[t] . Sigma1 +
          Sigma2 . S[t] . Sigma1 . Sigma1 .
          Sigma1]/((FNorm2[Sigma1] +
            FNorm2[Sigma2]) (FNorm2[Sigma2 . Sigma2 . S[t] . Sigma1] +
            FNorm2[Sigma2 . S[t] . Sigma1 . Sigma1]))];
    {Plot[{ratio[t], 0, 0.5}, {t, 0, 2 Pi}, PlotRange -> {0, 1}], {MatrixForm[Simplify[Sigma2]], MatrixForm[Simplify[S[Pi/2] . Sigma1]]}},
  {r, 0.1, 20}]
  ```
  Unfortunately, it shows that rank does not affect the works case alignment (depth of "spikes"), although rank significantly affects the range (width of "spikes") of inter-layer alignment to have good alignment. The numerical results also suggest when $S$ fully misaligns $Sigma_1$ and $Sigma_2$, the worst case alignment is achieved.
  The worst case alignment is determined by the difference between $Sigma_1$ and $Sigma_2$, instead.

  This results suggest we must consider the inter-layer alignment to develop a rank-dependent alignment bound.
  Nevertheless, the impact of the rank and "width" may be very imperative because in wider networks, the inter-layer alignment may be much worse considering the curse of dimensionality. In this case, a wide spike ensures the practical network still has good alignment.
  Low-rankness also improves the best alignment. If the inter-layer alignment is empirically good or moderate, the alignment will be heavily impacted by rank.
]

#example(title: [Example (Effects of Inter-Layer Alignment on $L_2$ Regularization and Flatness)])[
  Assume as above.

  We wonder whether inter-layer alignment can be imposed by some implicit regularization of (S)GD. Candidates include $L_2$ regularization and flatness. Under $2$-layer and square setting, they turn out to coincide since $norm(H)_F^2 = dim input dot (norm(Sigma_1)^2 + norm(Sigma_2)^2) prop norm(W_1)^2 + norm(W_2)^2$.
  Therefore, we only care about whether $L_2$ regularization benefits from inter-layer alignment. This hints at that the inter-layer alignment can also be imposed by flatness bias, even though through are more complicated paths for deeper networks.

  Therefore, we seek to change $(Sigma_1, Sigma_2)$ to reduce $L_2$ norm while keeping $Sigma_2 S Sigma_1$ unchanged.
  Consider the following example: $S$ is a permutation matrix. Then $Sigma_2 S Sigma_1 = Sigma_2 S Sigma_1 S^top S$ can be seen as the mis-permuted inner product between the singular values. Since the same set of values has the largest inner product when they are aligned, such configuration is suboptimal. If one replace $S$ by $I$ in $Sigma_2 S Sigma_1 S^top$, then we will have a diagonal matrix with strictly larger diagonal entries. Then by reducing diagonals in $Sigma_1$, we can compensate the increase by the aligning, leaving $Sigma'_2 Sigma'_1 S^top S = Sigma_2 S Sigma_1$ unchanged while $norm(Sigma'_2)^2 + norm(Sigma'_1)^2$ reduced.

  This example suggests flatness indeed benefit from alignment.
]

However, in the above approximation-theoretic example, the flatter or $L_2$-smaller alternative may be far from the current minima and there is seemingly no guarantee that optimizer will prefer them.
We need a better alternative, that is at least connected to the current minima. Then with suitable regularization or large learning rates, the optimizer will move to the flatter solution.

#TODO[
  Derive an attempt where the top Hessian eigenvalue is used to measure flatness instead of Hessian trace. The former is preferred because many flatness theories and stability argument are based on the top eigenvalue instead of the trace.
]

#let altSigma = $tilde(Sigma)$

#attempt[
  Assume that $X X^top = I$ and DLN is square and 2-layered. The alignment then is as above. $L_2$ regularization loss is $norm(Sigma_2)^2 + norm(Sigma_1)^2$.


  Now we seek whether there are adjacent (not necessarily diagonal or have positive elements) $(altSigma_1, altSigma_2)$ such that
  $
    altSigma_2 S altSigma_2 = Sigma_2 S Sigma_1
  $
  and $F := norm(altSigma_1)^2 + norm(altSigma_2)^2$ is smaller.
The constraint can be rewritten as $C(altSigma_1, altSigma_2) := altSigma_2 S altSigma_2 - Sigma_2 S Sigma_1 = 0$ or ${C_(i, j) = 0}$ holds at the same time.
  Then we seek whether there exists a direction of modification from $(Sigma_1, Sigma_2)$ that is perpendicular to all $(partial C_(i, j)) / (partial (altSigma_1, altSigma_2)) = 0$ and is not perpendicular to $(partial F) / (partial (altSigma_1, altSigma_2)) = vectorize(altSigma_1, altSigma_2)$.

  Computing the gradients:
  #grid(columns: (1fr, 1fr, 0.5fr))[
    $
      dd C_(i, j)
      =& dd trace((altSigma_2 S altSigma_1)_(i, j))
      = dd trace(e_i^top altSigma_2 S altSigma_1 e_j)\
      =& trace(e_j e_i^top dd altSigma_2 S altSigma_1) + trace(e_j e_i^top altSigma_2 S dd altSigma_1)\
      =& trace(S altSigma_1 e_j e_i^top dd altSigma_2 ) + trace(e_j e_i^top altSigma_2 S dd altSigma_1)\
    $
  ][
    $
      (partial C_(i, j)) / (partial altSigma_2) |_(altSigma_1 = Sigma_1)
      =& e_i e_j^top Sigma_1^top S^top = e_i e_j^top Sigma_1 S^top \
    $
  ][
    $
      (partial C_(i, j)) / (partial altSigma_1) |_(altSigma_2 = Sigma_2)
      =& S^top Sigma_2 e_i e_j^top.
    $
  ]


  Focus on the gradient w.r.t. $altSigma_2$ and vectorize it:
  $
    (partial C_(i, j)) / (partial vectorize(altSigma_2)) |_(altSigma_1 = Sigma_1)
    = vectorize(e_i e_j^top Sigma_1 S^top)
    = vectorize([(Sigma_1 S^top)_(j, dot) at i])
    = vectorize([sigma_(1, j) dot S_(dot, j)^top at i])
  $
  The following is similar for gradients #wrt $altSigma_1$. However, we use column vectorization for simplicity. Note that the full $(partial C_(i, j)) / (partial vectorize(altSigma_1, altSigma_2))$ is done by concatenating the two vectorized gradients and using different vectorization axis does not induce interference.
  $
    (partial C_(i, j)) / (partial colvectorize(altSigma_1)) |_(altSigma_2 = Sigma_2)
    =& colvectorize(S^top Sigma_2 e_i e_j^top)
    =& colvectorize([(S^top Sigma_2)_(dot, i) at (dot, j)])
    =& colvectorize([sigma_(2, i) dot S_(i, dot)^top at (dot, j)])
  $

  Now observe the structure of the above gradients. One can see that (the non-zeros ones of ) $altSigma_2$-gradients are orthogonal:
  - If two gradients correspond to different $i$, then they will different "rows" to hold the only non-zero row and they will have zero inner product.
  - For two gradients corresponding to the same $i$, they will have different column from $S$ at the $i$-th row. Since $S$ is an orthogonal matrix, the columns are orthogonal and so are the gradients.
  Similarly arguments can be made for $altSigma_1$-gradients. As a result, the unitized concatenated gradients form a basis:
  $
    {
      v_(i, j) = II[sigma_(1, j)^2 + sigma_(2, i)^2 > 0] dot 1/sqrt(sigma_(1, j)^2 + sigma_(2, i)^2)  mat(colvectorize([sigma_(2, i) dot S_(i, dot)^top at (dot, j)]); vectorize([sigma_(1, j) dot S_(dot, j)^top at i]))
    }_(i, j)
  $

  If the direction to reduce $F$ is fully contained in the above subspace, then any modification perpendicular to the subspace will also be perpendicular to the $F$-reducing direction. Otherwise, the residual of such directions from the subspace is a good direction of modification (although infinitesimal).

  Therefore, any particular $F$-reducing directions must be contained in the subspace spanned by the above vectors, including the most fast one, #ie, the gradient of $F$ w.r.t. $(altSigma_1, altSigma_2)$.

  To test where it is fully contained in the subspace, we can check whether the projection of $F$ on to the subspace can fully recover the norm of $F$. That is, check whether
  $
    norm((partial F) / (partial (altSigma_1, altSigma_2)))^2 =^? sum_(i, j) inner(v_(i, j), (partial F) / (partial (colvectorize(altSigma_1), vectorize(altSigma_2))))^2.
  $
  The computation: $norm((partial F) / (partial (altSigma_1, altSigma_2)))^2 = norm(Sigma_1)^2 + norm(Sigma_2)^2$, and

  $
    sum_(i, j) inner(v_(i, j), (partial F) / (partial (colvectorize(altSigma_1), vectorize(altSigma_2))))^2
    =& sum_(i, j) inner(1/sqrt(sigma_(1, j)^2 + sigma_(2, i)^2)  mat(colvectorize([sigma_(2, i) dot S_(i, dot)^top at (dot, j)]); vectorize([sigma_(1, j) dot S_(dot, j)^top at i])), (colvectorize(Sigma_1), vectorize(Sigma_2)))^2\
    =& sum_(i, j) 1/(sigma_(1, j)^2 + sigma_(2, i)^2) (inner([sigma_(2, i) dot S_(i, dot)^top at (dot, j)], Sigma_1) + inner([sigma_(1, j) dot S_(dot, j)^top at i], Sigma_2))^2\
    =& 4 sum_(i, j) (sigma_(1, j) sigma_(2, i) S_(i, j))^2/(sigma_(1, j)^2 + sigma_(2, i)^2)
    <= 4 sum_(i, j) (sigma_(1, j) sigma_(2, i) S_(i, j))^2/(2 sigma_(1, j) sigma_(2, i))  quad quad (2 a b <= a^2 + b^2; "equality iff" sigma_(1, j) = sigma_(2, i))\
    =& 2sum_(i, j) (sqrt(sigma_(1, j)) sqrt(sigma_(2, i)) S_(i, j))^2
    = 2sum_(i, j) (sqrt(Sigma_2) S sqrt(Sigma_1))_(i, j)^2 = 2norm(sqrt(Sigma_2) S sqrt(Sigma_1))^2
    =  2 trace(Sigma_2 S Sigma_1 S^top) \
    <=& sum_(i) 2 sigma_(1, i) sigma_(2, i) quad quad (#text(size: 8pt)[von Neumann's trace inequality; equality iff $Sigma_2$ and $S Sigma_1 S^top$ shares singular vectors, #ie $S = I$] )\
    <=& sum_(i) (sigma_(1, i)^2 + sigma_(2, i)^2) quad quad (2 a b <= a^2 + b^2; #text[equality iff $sigma_(1, i) = sigma_(2, i)$])\
    =&  norm(Sigma_1)^2 + norm(Sigma_2)^2.
  $

  To summarize, for 2-layer and square DLNs, a minima is locally flattest or $L_2$ regularized only if inter-layer alignment happens.
  Otherwise, we can find adjacent minima the maintains the same functional while being flatter or more $L_2$ regularized.
  Additional necessary conditions include isotropy and balancedness.
]

#TODO(title: [TODO (Internal Regularization Gradient)])[
  For the quantitative version of the above analysis, we need a measure on how the network is regularized. A candidate is the residual gradient that decreases the weight norms while maintaining $W_(L:1)$ unchanged.

  Since this gradient only affects the "internal" implementation of weights without changing the "external" behaviour of the network on any input, such residual gradients can be named as "internal" regularization gradients.
]

#question[
  The above argument is surprising that all singular values are aligned. This is in wild contrast with @mulayoff_unique_2020 where only one singular vector is proved to be aligned. This may be because $L_2$ regularization is much stronger than top-eigenvalue flatness. If similar results can be proved under ideal trace-measured flatness, then it is possibly because trace-measured flatness optimality somehow put stronger constraints on all "directions". It then leads to the questions regarding the interpolation between one and all directions: when minima is locally flattest in terms of top-$k$ eigenvalues, will there be exactly $k$ singular-aligned paths?
]

The above argument painlessly extends to deeper DLNs under $L_2$ regularization. However, it requires more efforts for flatness drives.

#set page(height: auto)
#attempt[
  Let's develop a more abstract version of the above argument's last parts.
  Let $G_1 = (partial F)/(partial altSigma_1)$ and $G_2 = (partial F) / (partial altSigma_2)$.

  Then we need to check
  $
    sum_(i, j) inner(v_(i, j), (colvectorize(G_1), vectorize(G_2)))^2
    =& sum_(i, j) 1/(sigma_(1, j)^2 + sigma_(2, i)^2) (inner(S^top Sigma_2 e_i e_j^top, G_1) + inner(e_i e_j^top Sigma_1 S^top, G_2))^2
    <= sum_(i, j) 1/(2 sigma_(1, j) sigma_(2, i)) (inner(S^top Sigma_2 e_i e_j^top, G_1) + inner(e_i e_j^top Sigma_1 S^top, G_2))^2\
    =& sum_(i, j) 1/(2 sigma_(1, j) sigma_(2, i)) (trace(G_1^top S^top Sigma_2 e_i e_j^top) + trace(G_2^top e_i e_j^top Sigma_1 S^top))^2
    = sum_(i, j) 1/(2 sigma_(1, j) sigma_(2, i)) (trace(G_1^top S^top Sigma_2 e_i e_j^top) + trace(Sigma_1 S^top G_2^top e_i e_j^top))^2\
    =& sum_(i, j) 1/(2 sigma_(1, j) sigma_(2, i)) inner(Sigma_2 S G_1 + G_2 S Sigma_1, e_i e_j^top)^2\
    =& 1/2 sum_(i, j)  inner(Sigma_2^(-1/2) (Sigma_2 S G_1 + G_2 S Sigma_1) Sigma_1^(-1/2), e_i e_j^top)^2
    = 1/2 norm(Sigma_2^(-1/2) (Sigma_2 S G_1 + G_2 S Sigma_1) Sigma_1^(-1/2))^2\
    =& 1/2 trace(Sigma_1^(-1/2) (G_1^top S^top Sigma_2 + Sigma_1 S^top G_2^top) Sigma_2^(-1/2) times Sigma_2^(-1/2) (Sigma_2 S G_1 + G_2 S Sigma_1) Sigma_1^(-1/2))\
    =& 1/2 trace( (G_1^top S^top Sigma_2 + Sigma_1 S^top G_2^top) Sigma_2^(-1) (Sigma_2 S G_1 + G_2 S Sigma_1) Sigma_1^(-1))\
    =& 1/2 trace( (G_1^top S^top Sigma_2 + Sigma_1 S^top G_2^top) (S G_1 Sigma_1^(-1) + Sigma_2^(-1) G_2 S) )\
    =& 1/2 trace( G_1^top S^top Sigma_2 S G_1 Sigma_1^(-1) + G_1^top S^top Sigma_2 Sigma_2^(-1) G_2 S + Sigma_1 S^top G_2^top S G_1 Sigma_1^(-1) +Sigma_1 S^top G_2^top Sigma_2^(-1) G_2 S)\
    =& 1/2 trace( G_1^top S^top Sigma_2 S G_1 Sigma_1^(-1) + Sigma_1 S^top G_2^top Sigma_2^(-1) G_2 S) + trace(G_1^top S^top G_2 S)\

  $

  By experimenting with scalars and identity $S$, where $(sigma_2 g_1 + sigma_1 g_2)^2 / (2 sigma_1 sigma_2) = (sigma_2 / sigma_1 g_1 + g_2)^2 / (sigma_2 / sigma_1) =: (p g_1 + g_2)^2 / p$ is unbounded, we find the above result is not upperbounded by $norm(G_1)^2 + norm(G_2)^2$. The problem exactly arises from the application of $2 sigma_1 sigma_2 <= sigma_1^2 + sigma_2^2$ (note that in the $L_2$ attempt, this is not a problem because $g_1, g_2$ also depend on $sigma_1, sigma_2$ and help controls the RHS; However, here we are dealing with more general and fixed $g_1, g_2$). Therefore, we remove this step and try another approach:
  $

    sum_(i, j) inner(v_(i, j), (colvectorize(G_1), vectorize(G_2)))^2
    =& sum_(i, j)^(sigma_(1, j)^2 + sigma_(2, i)^2 > 0) 1/(sigma_(1, j)^2 + sigma_(2, i)^2) inner(Sigma_2 S G_1 + G_2 S Sigma_1, e_i e_j^top)^2\
    =& sum_(i, j)^(sigma_(1, j)^2 + sigma_(2, i)^2 > 0) (sigma_(2, i) (S G_1)_(i, j) + sigma_(1, j) (G_2 S)_(i, j))^2/(sigma_(1, j)^2 + sigma_(2, i)^2)
    = sum_(i, j)^(sigma_(1, j)^2 + sigma_(2, i)^2 > 0) (sigma_(2, i)/sigma_(1, j) (S G_1)_(i, j) +  (G_2 S)_(i, j))^2/((sigma_(2, i) / sigma_(1, j))^2 + 1) \
  $
  We then bound the terms one by one and independently. By computing derivatives and setting them to $0$, one can prove if $p >= 0$ then
  $
    (p a + b)^2/(p^2 + 1)
    <=& cases(
      a^2 + b^2 "if" sign(a) = sign(b)\; #text[equality iff $p = a/b$],
      a^2 "if" sign(a) != sign(b) and |a| > |b|\; #text[equality iff $p = infinity$],
      b^2 "if" sign(a) != sign(b) and |a| <= |b|\; #text[equality iff $p = 0$]
    ) \
    <=& a^2 + b^2
  $
  Equality holds iff $p = a/b$.
  Corresponding $sigma_(2, i) / sigma_(1, j) >= 0$ to $p$, we have
  $
    sum_(i, j)^(sigma_(1, j)^2 + sigma_(i, j)^2 > 0) inner(v_(i, j), (colvectorize(G_1), vectorize(G_2)))^2
    <=& sum_(i, j)^(sigma_(1, j)^2 + sigma_(2, i)^2 > 0) ((S G_1)_(i, j)^2 + (G_2 S)_(i, j)^2)
    <=& norm(S G_1)^2 + norm(G_2 S)^2 = norm(G_1)^2 + norm(G_2)^2.
  $
  Now we derive the condition for the equality.
  The last inequality requires the submatrices of $S G_1$ and $G_2 S$ selected by zero diagonals of $Sigma_1, Sigma_2$ are also zero.
  Now we turn to indices $(i, j)$ such that at least one of $sigma_(1, j)$ and $sigma_(2, i)$ is non-zero. If one of them is zero, then $(sigma_(2, i) (S G_1)_(i, j) + sigma_(1, j) (G_2 S)_(i, j))^2/(sigma_(1, j)^2 + sigma_(2, i)^2) = II[sigma_(2, i) != 0] dot (S G_1)_(i, j)^2 + II[sigma_(1, j) != 0] (G_2 S)_(i, j)^2$ and it equals $(S G_1)_(i, j)^2 + (G_2 S)_(i, j)^2$ iff the zero-coefficient term is also zero. Therefore, equality also implies that the rows of $S G_1$ corresponding to zero diagonals of $Sigma_2$ must be zero and the $Sigma_1$-zero columns of $G_2 S$ must be zero. Note that this property implies the former zero-submatrix property and we only need to memorize the latter.
  For the rest of the indices (${i: sigma_(2, i) != 0} times {j: sigma_(1, j) != 0}$), equality implies
  $
    sigma_(2, i) / sigma_(1, j) = (S G_1)_(i, j) / (G_2 S)_(i, j)\
    sigma_(2, i) dot (G_2 S)_(i, j) = sigma_(1, j) dot (S G_1)_(i, j)\
  $
  Combining the property under equality that $sigma_(2, i) = 0 => (S G_1)_(i, j) = 0$ and $sigma_(1, j) = 0 => (G_2 S)_(i, j) = 0$, the above equation can be extended to all indices $(i, j)$ and we  have the following property under equality:
  $
    Sigma_2 G_2 S = S G_1 Sigma_1.
  $
]<attempt:abstract>
#set page(height: auto)

#attempt[
  Assume that $X X^top  = I$ and the DLN is square but with more layers.

  We seek whether we can find a flatter solution around a inter-layer misaligned minima.
  The Hessian trace is
  $
    trace(H) = sum_i norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2
  $
  Consider the consecutive $l$ and $l+1$ layers ($l in [1, L-1]$). Compute the gradients of the Hessian #wrt $Sigma_l$:
  $
    dd trace(H)
    =&
          sum_(i < l) dd norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2
        + sum_(i > l) norm(W_(L:i+1))^2 dot dd norm(W_(i-1:1))^2 \
    =&
          2 sum_(i < l) dd trace(W_(L:i+1)^top dd W_(L:i+1)) dot norm(W_(i-1:1))^2
        + 2 sum_(i > l) norm(W_(L:i+1))^2 dot trace(W_(i-1:1)^top dd W_(i-1:1)) \
    =&
          2 sum_(i < l) dd trace(W_(L:i+1)^top W_(L:l+1) U_l dd Sigma_l V_l^top W_(l-1:i+1)) dot norm(W_(i-1:1))^2
        + 2 sum_(i > l) norm(W_(L:i+1))^2 dot trace(W_(i-1:1)^top W_(i-1:l+1) U_l dd Sigma_l V_l^top W_(l-1:1)) \
    =&
          2 sum_(i < l) dd trace(V_l^top W_(l-1:i+1) W_(L:i+1)^top W_(L:l+1) U_l dd Sigma_l) dot norm(W_(i-1:1))^2
        + 2 sum_(i > l) norm(W_(L:i+1))^2 dot trace(V_l^top W_(l-1:1) W_(i-1:1)^top W_(i-1:l+1) U_l dd Sigma_l) \
  $
  As a result, we have
  $
    (partial trace(H)) / (partial Sigma_l)
    =&
          2 sum_(i < l) (V_l^top W_(l-1:i+1) W_(L:i+1)^top W_(L:l+1) U_l)^top dot norm(W_(i-1:1))^2
        + 2 sum_(i > l) norm(W_(L:i+1))^2 dot (V_l^top W_(l-1:1) W_(i-1:1)^top W_(i-1:l+1) U_l)^top \
    =&
          2 sum_(i < l) (V_l^top W_(l-1:i+1) W_(l-1:i+1)^top W_(l)^top W_(L:l+1)^top W_(L:l+1) U_l)^top dot norm(W_(i-1:1))^2
        + 2 sum_(i > l) norm(W_(L:i+1))^2 dot (V_l^top W_(l-1:1) W_(l-1:1)^top W_l^top W_(i-1:l+1)^top W_(i-1:l+1) U_l)^top \
    =&
          2 sum_(i < l) U_l^top  W_(L:l+1)^top W_(L:l+1) W_(l) W_(l-1:i+1) W_(l-1:i+1)^top V_l dot norm(W_(i-1:1))^2
        + 2 sum_(i > l) norm(W_(L:i+1))^2 dot U_l^top W_(i-1:l+1)^top W_(i-1:l+1)  W_l W_(l-1:1) W_(l-1:1)^top V_l \
  $

  The gradient seems too complicated to proceed.
]<attempt:hessian_implies_inter-layer_alignment:the_whole_trace>

#attempt[
  In the last @attempt:hessian_implies_inter-layer_alignment:the_whole_trace, the gradient of $trace(H)$ #wrt the two adjacent layers are too complicated.
  This may be because we are trying to reduce the Hessian trace including all layers. In contrast, we focus only on the 2 adjacent layers. We wonder whether we can only taking gradients on the restricted Hessian trace that only includes the 2 adjacent layers. It seems possible because we constraint the two-layer product $W_(l+1:l)$ to be unchanged so that they will not affect other layers.

  Indeed, for other terms in the Hessian trace $sum_(i in.not {l, l + 1}) norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2$ all takes $W_(l+1:l)$ together. Therefore, we only need to optimize $F = trace_(l, l+1)(H) := norm(W_(L:l+1))^2 dot norm(W_(l-1:1))^2 + norm(W_(L:l+2))^2 dot norm(W_(l:1))^2$.

  The gradient of $F$ can be computed through
  $
    dd F = dd trace_(l, l+1)(H)
    =&  (dd norm(W_(L:l+1))^2) dot norm(W_(l-1:1))^2 + norm(W_(L:l+2))^2 dot (dd norm(W_(l:1))^2) \
    =&  2 trace(W_(L:l+1)^top dd W_(L:l+1)) dot norm(W_(l-1:1))^2 + 2 norm(W_(L:l+2))^2 dot trace(W_(l:1)^top dd W_(l:1)) \
    =&  2 trace(W_(L:l+1)^top W_(L:l+2) dd W_(l+1)) dot norm(W_(l-1:1))^2 + 2 norm(W_(L:l+2))^2 dot trace(W_(l:1)^top dd W_l W_(l-1:1)) \
    =&  2 trace(V_(l+1)^top W_(L:l+1)^top W_(L:l+2) U_(l+1) dd Sigma_(l+1)) dot norm(W_(l-1:1))^2 + 2 norm(W_(L:l+2))^2 dot trace(V_(l)^top W_(l-1:1) W_(l:1)^top U_l dd W_l ) \
    =&  2 trace(Sigma_(l+1) U_(l+1)^top W_(L:l+2)^top W_(L:l+2) U_(l+1) dd Sigma_(l+1)) dot norm(W_(l-1:1))^2 + 2 norm( W_(L:l+2))^2 dot trace(V_(l)^top W_(l-1:1) W_(l-1:1)^top V_l Sigma_l dd W_l ).
  $
  As a result, we have
  $
    G_1 = (partial F) / (partial Sigma_(l))
    =&  2 norm( W_(L:l+2))^2 dot Sigma_l V_(l)^top W_(l-1:1) W_(l-1:1)^top V_l \
    G_2 = (partial F) / (partial Sigma_(l+1))
    =&  2 norm(W_(l-1:1))^2 dot U_(l+1)^top W_(L:l+2)^top W_(L:l+2) U_(l+1) Sigma_(l+1).
  $

  Combining the result from @attempt:abstract, we have the following balancedness condition for the minima to be locally flattest:
  $
   norm(W_(L:l+2))^2 dot W_(l:1) W_(l:1)^top = norm(W_(l-1:1))^2 dot W_(L:l+1)^top W_(L:l+1), l <= L - 1
  $

  Beautiful.
]

An immediate implication is $norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2$ remains unchanged across all layers $i$.
This allows us to merge the two summations in the dominator of $agnosticPart$.

#summary[
  #link("https://box.nju.edu.cn/lib/9aaaadb6-93c6-4cd9-b244-721dd25e2278/file/pz-2025-02-15.pdf")
]

#empirical(
  motivation: [Checking how the above condition is satisfied in practice.],
  setting: [
    MNIST without task partition, SGD, 2-10 layers of square DLN, whitened and linearly interporlatable data.
    - *Balancedness*: Balancedness is measured by $norm(alpha dot "LHS" - "RHS")_F^2 / ((norm(alpha dot "LHS")_F^2 + norm("RHS")_F^2) / 2)$, where $alpha$ is optionally used to minimize the difference measure without changing directional properties. For neighbour balancedness, $alpha := 1$. Since sectional balancedness is sometimes bad, $alpha$ is optimized to $alpha := inner("LHS", "RHS") / norm("LHS")_F^2$ to minimize the numerator.
  ],
  record: link("https://www.comet.com/hellway/balancedness/view/VJrM4cxSXptn0Sh8exn5FY2zC/panels")
)[
  When $L_2$ regularization is used, the neighbour balancedness is very good.

  However, when no $L_2$ regularization is used, flatness alone can only drive sectional balancedness for middle sections.
  Even in these sections, the balancedness is not ideal.
]<experiment:balancedness>

Therefore, we will focus on the $L_2$-regularized case with the neighbour balancedness condition.

#TODO[Flatness-driven balancedness and simplification to $agnosticPart$]

#TODO[Quantify distance to neighbour balancedness]

We make the following simplifications to $agnosticPart$ assuming the neighbour balancedness:
- `vanilla`: As it is.
- `singular`: Assuming the singular alignment is good and $agnosticPart$ simplifies to products between singular values:
    $
      norm(sum_(i) Sigma_(L:i+1) Sigma_(i+1)^top Sigma_(L:1) Sigma_(i-1)^top Sigma_(i-1))_F^2 / (sum_i norm(Sigma_(L:i+1))^2 dot norm(Sigma_(i-1:1))^2 dot sum_i norm(Sigma_(L:i+1)^top Sigma_(L:1) Sigma_(i-1:1)^top)^2)
    $
- `one_singular`: Assuming all $Sigma_i$ are almost identical as implied by neighbour balancedness, and $agnosticPart$ simplifies to
    $
      norm(L dot Sigma^(3 L - 2))_F^2 / (sum_i norm(Sigma^(L-i))^2 dot norm(Sigma^(i-1))^2 dot L norm(Sigma^(2 L -1))^2)
    $
    We take the singular values of the middle layers in experiments.
- `trace_denominator_simplified`: We assert the following empirically-verified lemma:
    #lemma[
      Let $X$ be a diagonal matrix with non-negative entries. Then $f(t) = norm(X^t)_F^2 dot norm(X^(1-t))_F^2$
      - is symmetric around $t = 1/2$
      - is convex
      - is monotonically decreasing in $t$ for $t in [0, 1/2]$
      - takes minimum at $t = 1/2$ and takes maximum at $t = 0, 1$
    ]<lemma:extremes>
    #proof[
      Symmetry is obvious.
      $
        f(t)
        =& (sum_i x_i^(2t)) (sum_j x_j^(2(1-t)))\
        =&  sum_(i, j) x_i^(2 t) x_j^(2(1-t)),\
        f'(t)
        =&  2 sum_(i, j) x_i^(2 t) x_j^(2(1-t)) (ln x_i - ln x_j),\
        f''(t)
        =& 4 sum_(i, j) x_i^(2 t) x_j^(2(1-t)) (ln x_i - ln x_j)^2 >= 0.
      $
      As a result, $f$ is convex.
      Therefore, $f$ takes the only minimum when $f'(t) = 0$. We then verify
      $
        f'(1/2)
        =&  sum_(i, j) x_i x_j (ln x_i - ln x_j)\
        =&  sum_(i, j: i!=j) x_i x_j (ln x_i - ln x_j)\
        =&  sum_(i, j: i < j) (x_i x_j (ln x_i - ln x_j) + x_j x_i (ln x_j - ln x_i)) \
        =& 0.
      $
      As a result, $f$ takes its minimum at $0$. The tendency of $f$ is obvious.
    ]

    As a result, we have $sum_i norm(Sigma_(L-i))^2 dot norm(Sigma_(i-1)^2) <= L dot norm(Sigma^(L-1))_F^2 dot norm(I) = L dot dim input dot norm(Sigma^(L-1))$ and
    $
      agnosticPart gt.approx norm(dot Sigma^(3 L - 2))_F^2 / (dim input dot norm(Sigma_(L-1))^2 dot norm(Sigma_(2 L -1))^2)
    $

    #TODO[
      This bounding is too loose. Consider bounding by continuousizing $f(t)$ and bounding the summation with integrals, as it is done in bounding $sum_(i=l)^r 1 / i$ by $integral_(l-1)^r 1/x dd x$. Be careful with the boundaries.
    ]
- `trace_denominator_tightened`: The above bound is very loose because it upperbounds the valley with the walls. We can use a tighter upperbound
  $
    sum_(i=0)^(L-1) f(i/(L-1)) >= f(0) + integral_0^(1) f(t) dd t
  $

  Computing the integral, assuming $x_i != x_j$:
  $
    integral_0^(1) f(t) dd t
    =& sum_(i, j) integral_0^(1) x_i^(2 t) x_j^(2(1-t)) dd t\
    =& 1/2 sum_(i, j) (x_i^2 - x_j^2)/(ln x_i  - ln x_j)\
    =& 1/2 sum_(i, j) (x_i + x_j) (x_i - x_j)/(ln x_i  - ln x_j)\
  $
  The part $(x_i - x_j)/(ln x_i  - ln x_j)$ looks like the inverse of the slope on curve $y = ln x$. We conjecture that the slope between $x_i, x_j$ can be bounded by the derivative at $(x_i + x_j) / 2$. 
  Indeed, this can be proved by
  $
    (x_i - x_j)/(ln x_i  - ln x_j)
    =& x_j (x_i/x_j - 1) / (ln x_i / x_j)
    =^([t := x_i / x_j])  x_j dot (t - 1) / (ln t)\
    <=& x_j (t+1)/2 
    =  (x_i + x_j) / 2
  $ 
  As a result, we have
  $
    integral_0^(1) f(t) dd t
    <=& 1/4 sum_(i, j) (x_i + x_j)^2
    = 1/4 (sum_(i, j) (x_i^2 + 2 x_i x_j + x_j^2))
    = 1/4 (L  + 2 x_i x_j + x_j^2)
  $
  Note that if $x_i = x_j$ for some $i, j$, the equality also holds.
- `rank`: The above approximate bound is very close to the definition of $erank$ of some $Sigma$ power, with the only difference that the powers in the two denominators are not the same. If we can reduce one $L$-power from both the numerator and the (right) denominator then we can have the rank of $Sigma^(L-1)$. A corollary of @lemma:extremes allows this to happen:
  #corollary[
    Let $Sigma$ be a diagonal matrix with non-negative entries. If $L >= 2$, then
    $
      norm(Sigma^(3 L - 2))^2 / (norm(Sigma^(L-1))^2 dot norm(Sigma^(2 L - 1))^2) >= norm(Sigma^(2 L - 2))^2 / (norm(Sigma^(L-1))^2 dot norm(Sigma^(L - 1))^2) =  trace((Sigma^(2(L-1)))^top Sigma^(2(L-1))) / trace(Sigma^(2(L-1)))^2 = 1/ erank(Sigma^(2(L-1))).
    $
  ]
  #proof[
    It is equivalent to prove
    $
      norm(Sigma^(3 L - 2))^2 dot norm(Sigma^(L - 1))^2 >= norm(Sigma^(2 L - 2))^2 dot norm(Sigma^(2 L - 1))^2.
    $
    The LHS and RHS are exactly @lemma:extremes's $f(t)$ with $X = Sigma^(4 L - 3)$ at $t approx 3/4$ and $t approx = 1/2$. Since $L >= 2$, we have RHS is closer to $t=1/2$ and is thus smaller according to @lemma:extremes.
  ]
  Therefore, we have
  $
    agnosticPart gt.approx 1/ (dim input dot erank(Sigma^(2(L-1)))).
  $

#empirical(
  motivation: [How well the above simplifications approximate the actual $agnosticPart$?],
  setting: [The same as @experiment:balancedness],
  record: link("https://www.comet.com/hellway/balancedness/view/VJrM4cxSXptn0Sh8exn5FY2zC/panels")
)[
  Under weight decay of $10^(-4)$, all approximations/bounds seem good except for `rank`, whose looseness is expected.

  Intriguingly, from #link("https://www.comet.com/embedded-panel/?chartId=f9IXZJ&projectId=5f5295b7360b404182aff4165974cc9e&viewId=VJrM4cxSXptn0Sh8exn5FY2zC"), even without weight decay, most approximations still work well. The most exceptional is `one_singular` with the singular values from middle layers. It hints at that there are some hidden indirect paths for simplification of $agnosticPart$.
]<experiment:bounds_for_agnostic_part>

=== Target-Dependent Part

#let dependentPart = $a_"dep"$
Now focus on
$
  dependentPart := ex(norm(sum_i W_(L:i+1) W_(L:i+1)^top Phi_2 W_(i-1:1)^top W_(i-1:1) X_1)^2) / (sum_(i) norm(W_(L:i+1))^2 dot norm(W_(i-1:1) X_1)^2 dot ex(sum_i norm(W_(L:i+1)^top Phi_2 W_(i-1:1)^top)^2))
$

Now we must consider the relation between tasks.
We first assume that the new task is generated from the old task by random rotation: Assume $R$ is a random orthogonal matrix that is uniformly distributed in terms of Haar measure. Then we have $X_2 = R X_1$ and $Phi_2 = Phi_1 R^top$.
Then
$
  dependentPart
  =&  trace(sum_i sum_j trace(W_(i-1:1)^top W_(i-1:1) ex(R Phi_1^top W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top Phi_1 R^top) W_(j-1:1)^top W_(j-1:1))) / (sum_i norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2 dot sum_i trace(W_(i-1:1) ex(R Phi_1^top W_(L:i+1) W_(L:i+1)^top Phi_1 R^top) W_(i-1:1)^top)) \
  =&  trace(sum_i sum_j trace(W_(i-1:1)^top W_(i-1:1) (trace(Phi_1^top W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top Phi_1) / (dim input) I ) W_(j-1:1)^top W_(j-1:1))) / (sum_i norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2 sum_i trace(W_(i-1：1) (trace(Phi_1^top W_(L:i+1) W_(L:i+1)^top Phi_1) / (dim input) I) W_(i-1:1)^top))\
  =& (1 / (dim input) sum_i sum_j norm(W_(i-1:1) W_(j-1:1)^top)^2 trace(Phi_1^top W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top Phi_1)) / (sum_i norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2 dot 1/(dim input) sum_i norm(W_(i-1:1))^2 dot norm(W_(L:i+1)^top Phi_1)^2)
$

Assume the old task is well-learned so that $W_(L:1) approx Phi_1$ and neighbour balancedness holds, then we have
$
  dependentPart
  approx& (1 / (dim input) sum_i sum_j norm(W_(i-1:1) W_(j-1:1)^top)^2 trace(W_(L:1)^top W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top W_(L:1))) / (sum_i norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2 dot 1/(dim input) sum_i norm(W_(i-1:1))^2 dot norm(W_(L:i+1)^top W_(L:1))^2)\
  approx& (1 / (dim input) sum_i sum_j norm(Sigma^(i + j - 2))^2 trace(Sigma^(2 (3 L - i - j)))) / (sum_i norm(W_(L:i+1))^2 dot norm(W_(i-1:1))^2 dot 1/(dim input) sum_i norm(Sigma^(i-1))^2 dot norm(Sigma^(2L - i))^2)\
  approx& (1 / (dim input) sum_i sum_j norm(Sigma^(i + j - 2))^2 dot norm(Sigma^(3 L - i - j))^2) / (sum_i norm(Sigma^(L-i))^2 dot norm(Sigma^(i-1))^2 dot 1/(dim input) sum_i norm(Sigma^(i-1))^2 dot norm(Sigma^(2L - i))^2)\
  >=& (1 / (dim input) L^2 dot norm(Sigma^(3/2 L - 1))^4) / (L dot norm(Sigma^(L-1))^2 dot norm(I)^2 dot 1/(dim input) L dot norm(Sigma^(2 L-1))^2 dot norm(I)^2) \
  =& (1 / (dim input) L^2 dot norm(Sigma^(3/2 L - 1))^4) / (L dot norm(Sigma^(L-1))^2 dot norm(I)^2 dot L dot norm(Sigma^(2 L-1))^2) \
  =& 1 / (dim input)^2 dot norm(Sigma^(3/2 L - 1))^4 / (norm(Sigma^(L-1))^2 dot norm(Sigma^(2L-1))^2)\
  >=& 1 / (dim input)^2 dot norm(Sigma^(3 L - 2))^2 / (norm(Sigma^(L-1))^2 dot norm(Sigma^(2L-1))^2) quad quad (norm(x)^4 = (sum_i x_i^2)^2 >= sum_i x_i^4 = norm(x dot.circle x)^2)\
  >=& 1 / ((dim input)^2 dot erank(Sigma^(2(L-1))))
$

== Tightening Bounds

One of the major looseness comes from the trace denominator:
$
  sum_(i) norm(Sigma^(L-i))^2 dot norm(Sigma^(i-1))^2 <= L dot norm(Sigma^(L-1))^2 dot norm(I)^2,
$
which upperbounds terms at LHS using their maximum according to @lemma:extremes.

However, numerical simulations
```mathematica
  Manipulate[
    Sigma = Function[{s, t}, DiagonalMatrix[{s^t, (s/2)^t, 1}]]; L = 5;
    Plot[FNorm2[Sigma[sigma, L t]]*FNorm2[Sigma[sigma, L (1 - t)]], {t, 0, 1}, PlotRange -> Full],
  {sigma, 1, 10}]
```
suggest the upperbound is too loose for most terms. In some cases, it is $dim input$ times looser than the actual value.

The ideal method is bounding summation by integration:
$
  sum_(i=1)^(L-1) f(i/(L-1)) <= L dot integral_(0)^1 f(t) dd t + f(0).
$
However, the integration that essentially comprises of $integral_0^1 a^(2 t) b^(2(1-t)) dd t = (a^2  - b^2) / (2 ln a - 2 ln b)$ contains logarithms, which is not easy to handle.

An alternative is using symmetry and convexity of $f$:
$
  sum_(i=0)^(L-1) f(i / (L-1))
  <=& 2 sum_(0 <= i <= (L - 1) / 2) f(i / (L-1)) quad quad (#text[By symmetry; note that term of $i = (L-1)/2$ is counted twice])\
  <=& 2 cases(
    (L + 1) / 2 (f(0) + f(1/2))/2 "if" L - 1 #text[is even so that $i$ can take $(L-1)/2$ at last],
    sum_(i=0)^ ((L-2) / 2) f(i / (L-1)) + f(1/2) "if" L - 1 #text[is odd so that always $i < (L - 1)/2$]
  )\
  <=& 2 cases(
    (L + 1) / 2 (f(0) + f(1/2))/2 "if" L - 1 #text[is even ],
    sum_(i=0)^((L-2) / 2) f(i / (L-1)) + f(1/2) "if" L - 1 #text[is odd]
  )
  <= 2 cases(
    (L + 1) / 2 (f(0) + f(1/2))/2 "if" L - 1 #text[is even ],
    sum_(j=0)^((L-2) / 2) f(j / L) + f(1/2) "if" L - 1 #text[is odd]
  )\
  <=& 2 cases(
    (L + 1) / 2 (f(0) + f(1/2))/2 "if" L - 1 #text[is even ],
    sum_(j=0)^((L-2) / 2) f(j / L) + f(1/2) "if" L - 1 #text[is odd]
  )
  <= 2 cases(
    (L + 1) / 2 (f(0) + f(1/2))/2 "if" L - 1 #text[is even ],
    sum_(j=0)^(L / 2) f(j / L)  "if" L - 1 #text[is odd]
  )\
  <=& 2 cases(
    (L + 1) / 2 (f(0) + f(1/2))/2 "if" L - 1 #text[is even ],
    (L/2 + 1) (f(0) + f(1/2))/2  "if" L - 1 #text[is odd]
  )<= (L / 2 + 1) (f(0) + f(1/2))
$

Then we have
$
  sum_(i=1)^(L) norm(Sigma^(L-i))^2 dot norm(Sigma^(i-1))^2
  =&  sum_(i=0)^(L-1) norm(Sigma^(i)) dot norm(Sigma^(L-1-i))^2 = sum_(i=0)^(L-1) f(i/(L-1)) \
  <=& (L/2 + 1) (norm(Sigma^(L-1))^2 dot norm(I)^2 + norm(Sigma^((L-1)/2))^2 dot norm(Sigma^((L-1)/2))^2)\
  <=& (L/2 + 1) norm(Sigma^(L-1))^2 dot (dim input + (trace(Sigma^(L-1)) dot trace(Sigma^(L-1))) / trace(Sigma^(L-1) Sigma^(L-1)))\
  =& (L / 2 + 1) norm(Sigma^(L-1))^2 dot (dim input + erank(Sigma^(L-1))).
$

Therefore, we have a improved bound for $agnosticPart$:
$
  agnosticPart >=& 1/((1/2 + 1/L) (dim input + erank(Sigma^(L-1))) erank(Sigma^(2(L-1))))
$

=== $f(t)$ as Effective Rank 

We see $f(t)$ as also reflecting the effective rank:
$
  norm(Sigma^(L-i))^2 dot norm(Sigma^(i-1))^2
  =& norm(Sigma^(L-1))^2 dot (norm(Sigma^(L-i))^2 dot norm(Sigma^(i-1))^2) / norm(Sigma^(L-1))^2\
  <=& norm(Sigma^(L-1))^2 dot (norm(Sigma^(min(i-1, L-1)))^2 dot norm(Sigma^(min(i-1, L-1)))^2) / norm(Sigma^(2 min(i-1, L-1)))^2\
  =& norm(Sigma^(L-1))^2 dot trace(Sigma^(2 min(i-1, L-1))^top)^2 / trace((Sigma^(2 min(i-1, L-1)))^2)\
  =&  norm(Sigma^(L-1))^2 dot erank(Sigma^(2min(L-i, i-1)))
$
As a result, we have
$
  agnosticPart >= 1/(2/L dot (sum_(i=0)^floor((L-1)/2) erank(Sigma^(2 i))) dot erank(Sigma^(2(L-1)))).
$

The bound for the target-dependent part can be similarly tightened. For the numerator, we have
$
  norm(Sigma^(i+j-2))^2 dot norm(Sigma^(3 L - i - j))^2
  =& norm(Sigma^(3L - 2))^2 dot (norm(Sigma^(i+j-2))^2 dot norm(Sigma^(3 L - i - j))^2) / norm(Sigma^(3L - 2))^2\
  >=& norm(Sigma^(3L - 2))^2 dot (norm(Sigma^max(i+j-2, 3L - i - j))^2 dot norm(Sigma^max(i + j - 2, 3 L - i - j))^2) / norm(Sigma^(2max(3L - 2, i + j - 2)))^2\
  =& norm(Sigma^(3L - 2))^2 dot erank(Sigma^(2max(3L - 2, i + j - 2))).
$
For the denominator, we have
$
  norm(Sigma^(i-1))^2 dot norm(Sigma^(2 L - i))^2
  =& norm(Sigma^(2L-1))^2 dot (norm(Sigma^(i-1))^2 dot norm(Sigma^(2 L - i))^2) /  norm(Sigma^(2L-1))^2\
  in& norm(Sigma^(2L-1))^2 dot [(norm(Sigma^max(i-1, 2L - i))^2 dot norm(Sigma^max(2 L - i, i-1))^2) /  norm(Sigma^(2 max(2L-1, i-1)))^2, (norm(Sigma^min(i-1, 2L-1))^2 dot norm(Sigma^min(i-1, 2 L - i))^2) /  norm(Sigma^(2min(2L-1, i-1)))^2]\
  in& norm(Sigma^(2L-1))^2 dot [erank(Sigma^(2max(i-1, 2L - i))), erank(Sigma^(2 min(i-1, 2L-i)))]\
$
Therefore, we have
$
  dependentPart >= 
$

= Relieving Assumptions

The above preliminary deduction assumes
- Both tasks are whitened
- Perfect neighbour balancedness
- The old task is well-learned
- The new task is generated by randomly the old input
- The correlation in the new task is centered

Considering time limit:
- Whitening assumption must be relaxed
- Perfect neighbour balancedness can be ensured by weight decay and is not required
- Well-learned assumption should be relaxed, but optionally
- It requires a lot more assumptions to constraint the behaviour of the new task, therefore it is optional.
- It is only meaningful after we relax the random rotation assumption.

== Relieving Whitening Assumption

First of all, we must bring $X_1$ and $X_2$ back when simplifying the alignment parts.

After relaxing the whitening assumption, the optimal $W_(L:1)$ under weight decay satisfies
$
  W_(L:1) = Phi_1 (X_1 X_1^top)^pinv 
$
where $(dot)^pinv$ denotes the Moore-Penrose pseudo-inverse, whose left and right pseudo-inverses are the same for symmetric matrices.
Therefore, we should be careful about 

Let $kappa$ be the conditional number of $X_1 X_1^top$ within the signal space:
$
  kappa := (sigma_(max)(V_Phi^top X_1 X_1^top V_Phi))/(sigma_(rank(Phi))(V_Phi^top X_1 X_1^top V_Phi)).
$



=== Forth-Order Momentums

Computing $ex(S A S^top B S A S^top)$, where $A, B$ are real-symmetric matrices and $S$ is a random orthogonal matrix.
Then we have
$
  ex(S A S^top B S A S^top)
  =& V_B ex(V_B^top S V_A Lambda_A V_A^top S^top V_B Lambda_B V_B^top S V_A Lambda_A V_A^top S^top V_B) V_B^top\
  =& V_B ex(S Lambda_A S^top Lambda_B S Lambda_A S^top) V_B^top\
$
Then we have
$
  ex(S Lambda_A S^top Lambda_B S Lambda_A S^top)_(i, j)
  =& sum_(k, l, p) ex(S_(i, k) Lambda_(A, k, k) S_(l, k) Lambda_(B, l, l) S_(l, p) Lambda_(A, p, p) S_(j, p))
$
We claim that $ex(S Lambda_A S^top Lambda_B S Lambda_A S^top)$ is diagonal: For $j!=i$, then at least of the $i, j$ and $l$-th rows of $S$ has an odd number of terms and the expectation is zero.
Therefore, we only care about the diagonal terms:
$
  ex(S Lambda_A S^top Lambda_B S Lambda_A S^top)_(i, i)
  =& trace(ex(e_i^top S Lambda_A S^top Lambda_B S Lambda_A S^top e_i))\
  =& trace(ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)Lambda_B)\
  =& inner(diagonal(ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)), vec(lambda)_B)
$
Now we look at the diagonals of the left term in the inner product:
$
  ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)_(j, j)
  =& ex((S_j^top Lambda_A S_i)^2)
$
For $j!=i$, $S_j|S_i$ are identically distributed given $S_i$. Therefore, only need to compute the trace of $ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)$ and the only outlier $ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)_(i, i)$ to recover the whole diagonal:
#grid(columns: (0.6fr, 1fr), inset: 4pt)[
The trace: 
$
  trace(ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top))
  =&  ex(trace(e_i^top S Lambda_A Lambda_A S^top e_i))\
  =&  ex(S^top Lambda_A Lambda_A S)_(i, i)\
  =& (trace(Lambda_A Lambda_A) / (dim S) I)_(i, i)\
  =& trace(Lambda_A Lambda_A) / (dim S)\
  =& norm(A)^2 / (dim S)
$
][
  The outlier:
  $
    ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)_(i, i)
    =& ex((S_i^top Lambda_A S_i)^2)=& ex(norm(Lambda_A^(1/2) S_i)^4).
  $
  It is the fourth-order moment of $Lambda_A^(1/2) S_i$, which is very close to the fourth-order moment of a Gaussian, except that it has the unit length.

  Let $K~cal(N)(0, dim S)$. Then we have $ex((K S_i)(K S_i)^top) = ex(K^2) ex(S_i S_i^top) = dim S times I/(dim S) = I$ and $K S_i ~ cal(N)(0, I), N = Lambda_A^(1/2) K S_i ~ cal(N)(0, Lambda_A)$. Using the formula for the fourth-order moment (#link("https://stats.stackexchange.com/q/589669")) of a Gaussian, we have
  $
    ex(norm(Lambda_A^(1/2) K S_i)^4)
    =& ex(K^4) dot ex(norm(Lambda^(1/2) S_i)^4)
    &=  ex(N^top  N N^top  N)
    = 2 trace(Sigma^2) + trace(Sigma)^2\
    =& 3 (dim S)^2 ex(norm(Lambda^(1/2) S_i)^4) &= 2 trace(Lambda_A^2) + trace(Lambda_A)^2
    = 2 norm(Lambda_A)^2 + trace(A)^2
  $
  And 
  $
    ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)_(i, i) = (2 norm(A)^2 + trace(A)^2) / (3 (dim S)^2)
    = ((2 + erank(A)) norm(A)^2) / (3 (dim S)^2)
  $
]
Therefore, for $j!=i$, we have
$

  ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)_(j, j)
  =& (norm(A)^2 / (dim S) - ((2 + erank(A)) norm(A)^2) / (3 (dim S)^2)) / (dim S - 1)
  =& (2 + (dim S - erank(A)) / (dim S - 1)) dot (norm(A)^2) / (3 (dim S)^2) 
$
Therefore, we have
$
  ex(S Lambda_A S^top e_i e_i^top S Lambda_A S^top)
  =& (2 + (dim S - erank(A)) / (dim S - 1)) dot (norm(A)^2) / (3 (dim S)^2) dot I + (((dim S) (erank(A)-1))/(dim S -1)) dot (norm(A)^2) / (3 (dim S)^2) dot e_i e_i^top 
$
and 
$
  ex(S Lambda_A S^top Lambda_B S Lambda_A S^top)_(i, i)
  =& trace(((2 + (dim S - erank(A)) / (dim S - 1)) dot (norm(A)^2) / (3 (dim S)^2) dot I + (((dim S) (erank(A)-1))/(dim S -1)) dot (norm(A)^2) / (3 (dim S)^2) dot e_i e_i^top) Lambda_B)\
  =& (2 + (dim S - erank(A)) / (dim S - 1)) dot (norm(A)^2) / (3 (dim S)^2) dot trace(Lambda_B) + (((dim S) (erank(A)-1))/(dim S -1)) dot (norm(A)^2) / (3 (dim S)^2) dot Lambda_B_(i, i),\
  ex(S Lambda_A S^top Lambda_B S Lambda_A S^top)
  =& (2 + (dim S - erank(A)) / (dim S - 1)) dot (norm(A)^2) / (3 (dim S)^2) trace(Lambda_B) dot I + (((dim S) (erank(A)-1))/(dim S -1)) dot (norm(A)^2) / (3 (dim S)^2) dot Lambda_B,\
  ex(S A S^top B S A S^top)
  =& (2 + (dim S - erank(A)) / (dim S - 1)) dot (norm(A)^2) / (3 (dim S)^2) trace(B) dot I + (((dim S) (erank(A)-1))/(dim S -1)) dot (norm(A)^2) / (3 (dim S)^2) dot B
$

Therefore, we have the following lemma:
#lemma[
  Let $A, B$ be real-symmetric matrices and $S$ be an uniformly distributed random orthogonal matrix. Then
  $
    ex(S A S^top B S A S^top)
    =& p_A dot (norm(A)^2) / (3 (dim S)^2) trace(B) dot I +  q_A dot (norm(A)^2) / (3 (dim S)^2) dot B,
  $
  where
  $
    p_A := 2 + (dim S - erank(A)) / (dim S - 1),
    q_A := ((dim S) (erank(A)-1))/(dim S -1).
  $
]

=== The Target-Agnostic Part


The agnostic part 
$
  agnosticPart := ex(norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^2) / (sum_(i) norm(W_(L:i+1))^2 dot norm(W_(i-1:1) X_1)^2 dot ex(sum_i norm(W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top)^2))
$
involves $X_2 X_2^top = S X_2 X_2^top S^top$, which leads to the forth moment of random orthogonal matrices.

In the numerator, we have 
$
  ex(norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^2)
  =&  sum_(i, j) trace( X_1^top W_(j-1:1)^top W_(j-1:1)  ex(X_2 X_2^top W_(L:1)^top W_(L:j+1) W_(L:j+1)^top W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top) W_(i-1:1)^top W_(i-1:1) X_1)\ 
  =&  sum_(i, j) trace( X_1^top W_(j-1:1)^top W_(j-1:1)  ex(S X_1 X_1^top S^top W_(L:1)^top W_(L:j+1) W_(L:j+1)^top W_(L:i+1) W_(L:i+1)^top W_(L:1) S X_1 X_1^top S^top) W_(i-1:1)^top W_(i-1:1) X_1)\ 
$
Thanks to the balancedness, $W_(L:1)^top W_(L:j+1) W_(L:j+1)^top W_(L:i+1) W_(L:i+1)^top W_(L:1)$ is symmetric.
Therefore, we have
$
  ex(norm(sum_i W_(L:i+1) W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top W_(i-1:1) X_1)^2)
  =& 
      norm(X_1 X_1^top)^2 / (3 (dim x)^2) sum_(i, j) (
        p_(X X^top) dot trace( W_(L:i+1) W_(L:i+1)^top W_(L:1) W_(L:1)^top W_(L:j+1) W_(L:j+1)^top) trace(X_1^top W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1) X_1)\
        &quad quad quad quad quad quad quad quad +q_(X X^top) dot trace( W_(L:i+1) W_(L:i+1)^top W_(L:1) W_(i-1:1)^top W_(i-1:1) X_1 X_1^top W_(j-1:1)^top W_(j-1:1) W_(L:1)^top W_(L:j+1) W_(L:j+1)^top)
      )\
  & (#text[The matrices multiplied with $X_1 X_1^top$ are symmetric and PSD])\
  >=& 
     sigma_(min)(X_1 X_1^top) dot norm(X_1 X_1^top)^2 / (3 (dim x)^2) sum_(i, j) (
        p_(X X^top) dot trace( W_(L:i+1) W_(L:i+1)^top W_(L:1) W_(L:1)^top W_(L:j+1) W_(L:j+1)^top) trace(X_1^top W_(i-1:1)^top W_(i-1:1) W_(j-1:1)^top W_(j-1:1) X_1)\
        &+q_(X X^top) dot trace( W_(L:i+1) W_(L:i+1)^top W_(L:1) W_(i-1:1)^top W_(i-1:1) X_1 X_1^top W_(j-1:1)^top W_(j-1:1) W_(L:1)^top W_(L:j+1) W_(L:j+1)^top)
      )\
  =&sigma_(min)(X_1 X_1^top)  dot norm(X_1 X_1^top)^2 / (3 (dim x)^2)  (
        p_(X X^top) dot sum_(i, j) norm(Sigma^(3L -i - j))^2 dot norm(Sigma^(i+j-2))^2
        +q_(X X^top) dot L^2 dot norm(Sigma^(3L - 2))^2
      )\
  >=&sigma_(min)(X_1 X_1^top)  dot norm(X_1 X_1^top)^2 / (3 (dim x)^2)  (
        p_(X X^top) dot ( norm(I)^2 + sum_(i, j: i+j>2) erank(Sigma^(2max(i+j-2, 3L - i - j))))
        +q_(X X^top) dot L^2 
      ) dot norm(Sigma^(3L - 2))^2\
  >=&sigma_(min)(X_1 X_1^top)  dot norm(X_1 X_1^top)^2 / (3 (dim x)^2)  (
        p_(X X^top) dot ( dim x + sum_(i, j: i+j>2) erank(Sigma^(2max(i+j-2, 3L - i - j))))
        +q_(X X^top) dot L^2 
      ) dot norm(Sigma^(3L - 2))^2
$

In the denominator, we have
$
  ex(sum_i norm(W_(L:i+1)^top W_(L:1) X_2 X_2^top W_(i-1:1)^top)^2) 
  =& norm(X_1 X_1^top)^2 / (3 (dim x)^2) (p_(X X^top) dot sum_i  norm(Sigma^(2L-i))^2 dot norm(Sigma^(i-1))^2 + q_(X X^top) dot L dot norm(Sigma^(2L-1))^2)\
  <=& norm(X_1 X_1^top)^2 / (3 (dim x)^2) (p_(X X^top) dot sum_i erank(Sigma^(2min(2L-i, i-1))) + q_(X X^top) dot L) dot norm(Sigma^(2L-1))^2\
$
and 
$
  norm(W_(i-1:1) X_1)^2 <= norm(W_(i-1:1))^2 dot sigma_max(X_1 X_1^top)
$
Therefore, we have
$
  agnosticPart >=& 
  1/kappa(X_1 X_1^top) dot (p_(X X^top) dot ( dim x + sum_(i, j: i+j>2) erank(Sigma^(2max(i+j-2, 3L - i - j)))) +q_(X X^top) dot L^2 ) / (
    (sum_(i) erank(Sigma^(2min(L-i, i-1))))
    (p_(X X^top) dot sum_i erank(Sigma^(2min(2L-i, i-1))) + q_(X X^top) dot L) 
    dot erank(Sigma^(2(L-1)))
  )\
  =& 1/kappa(X_1 X_1^top) dot (p_(X X^top) dot 1/L ( dim x + sum_(i, j: i+j>2) erank(Sigma^(2max(i+j-2, 3L - i - j))))  +q_(X X^top)) / (
    (1/L sum_(i) erank(Sigma^(2min(L-i, i-1))))
    (p_(X X^top) dot 1/L sum_i erank(Sigma^(2min(2L-i, i-1))) + q_(X X^top)) 
    dot erank(Sigma^(2(L-1)))
  )\
$

=== The Target-Dependent Part

The numerator is 
$
  &1/(dim input) sum_i sum_j trace(W_(j-1:1)^top W_(j-1:1) X_1 X_1^top W_(i-1:1)^top W_(i-1:1)) dot trace(Phi_1^top W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top Phi_1)\
  =& 1/(dim input) sum_i sum_j trace(W_(j-1:1)^top W_(j-1:1) X_1 X_1^top W_(i-1:1)^top W_(i-1:1)) dot trace(X_1 X^top W_(L:1)^top W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top W_(L:1) X_1 X_1^top)\
  >=& (sigma_(min)(X_1 X_1^top))^3/(dim input) sum_i sum_j trace(W_(j-1:1)^top W_(j-1:1) X_1 X_1^top W_(i-1:1)^top W_(i-1:1)) dot trace( W_(L:1)^top W_(L:i+1) W_(L:i+1)^top W_(L:j+1) W_(L:j+1)^top W_(L:1))\
  >=& (sigma_(min)(X_1 X_1^top))^3/(dim input) sum_i sum_j norm(Sigma^(i+j-1))^2 dot norm(Sigma^(3L - i - j))^2\ 
$

The denominator is similar.

The joint alignment is
$
  a_"joint"
  >=& 1/kappa(X_1 X_1^top) dot (p_(X X^top) dot (1 + (3 dim input dot sigma_(min)^2(X_1 X_1^top))/norm(X_1 X_1^top)^2) dot ( dim x + sum_(i, j: i+j>2) erank(Sigma^(2max(i+j-2, 3L - i - j)))) +q_(X X^top) dot L^2 ) / (
    (sum_(i) erank(Sigma^(2min(L-i, i-1))))
    (p_(X X^top) dot (1 + (3 dim input dot sigma_(min)^2(X_1 X_1^top))/norm(X_1 X_1^top)^2) dot sum_i erank(Sigma^(2min(2L-i, i-1)))  + q_(X X^top) dot L) 
    dot erank(Sigma^(2(L-1)))
  )\
		>=& underbrace(1/kappa(X_1 X_1^top), "long-tailed-ness of input data") dot underbrace((p_(X X^top) dot (1 + (3 dim x dot sigma_(min)^2(X_1 X_1^top))/norm(X_1 X_1^top)^2) dot  1/L ( dim x + sum_(i, j: i+j>2) erank(Sigma^(2max(i+j-2, 3L - i - j))))  +q_(X X^top)) / (	
    	p_(X X^top) dot (1 + (3 dim x dot sigma_(min)^2(X_1 X_1^top))/norm(X_1 X_1^top)^2) dot 1/L sum_i erank(Sigma^(2min(2L-i, i-1))) + q_(X X^top)
    	
  	), "rank of input data")
    dot underbrace(1 / ((1/L sum_(i) erank(Sigma^(2min(L-i, i-1)))) dot erank(Sigma^(2(L-1)))), "rank of ground truth")\
$
We remark that $r(X_1 X_1^top) = (1 + (3 dim input dot sigma_(min)^2(X_1 X_1^top))/norm(X_1 X_1^top)^2)$ reflects the rank and how long-tailed the input data is.
The more rank, the less $p_(X_1 X_1^top)$ and $r(X_1 X_1^top)$ are.
Therefore, the low-rank input data in captured by the left part and the whitened case is captured by the right part.



== Relieving Neighbour Balancedness

As @experiment:bounds_for_agnostic_part reveals, although without neighbour balancedness, $agnosticPart$ of DLN trained by  zero weight decay can still be well approximated by singular values from the middle layers.

Many works have proved that under gradient flow, although neighbour balancedness does not exactly holds, how closed to it is *preserved*:
$
  (dd)/(dd t) (W_i W_i^top - W_(i+1)^top W_(i+1)) = 0.
$
Therefore, if the difference is small at beginning (#eg, small weight initialization, corresponding to rich training) and the training encourages weights to increase the weights, the learned weights will be approximately aligned.


Then we must decide whether the phenomenon revealed in @experiment:bounds_for_agnostic_part is due to flatness or the implicit regularization of (approximated) gradient flow. An heuristic way is that varying learning rate: flatness is preferred by large learning rates while gradient flow is only approximated in small learning rates.
#empirical(
  motivation: [Checking whether the phenomenon revealed in @experiment:bounds_for_agnostic_part is due to flatness or the implicit regularization of (approximated) gradient flow.],
  setting: [Learning rate is varied across ${1,2,4,6,8,10,12}$; The relative difference between `vanilla` `one_singular` is measured],
  record: [
      - #link("https://www.comet.com/hellway/balancedness-is-not-required/view/63kRBXhi0BM0IlnaM4QoyXKpl/panels")
      - #link("https://www.comet.com/embedded-panel/?chartId=YAQn5K&projectId=a3094fc0488d4ce08719640c5a0eded4&viewId=63kRBXhi0BM0IlnaM4QoyXKpl")]
)[
  Generally speaking, the relative difference decreases as the learning rate decreases, #ie gradient descent gets closer to gradient flow.

  The exceptions are explainable: when learning rate is too small, the network is under-trained and the updates are not large enough compared to initialization; when learning rate is too large, the training diverges (check enormous empirical loss).

  Therefore, we heuristically decide that the phenomenon revealed in @experiment:bounds_for_agnostic_part is due to the implicit regularization of (approximated) gradient flow.

  However, we shall not presume that the approximation is very good, because the weight norms do not increase too much (#link("https://www.comet.com/embedded-panel/?chartId=U9gsaV&projectId=a3094fc0488d4ce08719640c5a0eded4&viewId=63kRBXhi0BM0IlnaM4QoyXKpl")). We must figure out why such small increase in weight can induce so good approximation of `one_singular` toward `vanilla`.
]

We now focus on the question raised after the above experiment:
#question[
  Given that the increase in weight is so small, why does the approximation of `one_singular` toward `vanilla` work so well?
]

The increase of course concentrates in top singular values. In these values, the increase is of course significant or amplified by the depth. On the other hand, these top singular values dominates the weights. Even if not, the marginal increase in the top singular values can be amplified by the depth, leading to exponential increase. Following such intuition, we come up the following example as a toy model on perhaps what is happening behind @experiment:bounds_for_agnostic_part:
#example[
  Assume the weights are diagonal.
  Let $k$ be some the index of a "reference" layer with diagonals ${sigma_i}$, while the entries of other layers are produced by perturbing from the reference by small ${Delta^l_i}$ whose absolute values are smaller than ${Delta_i}$ correspondingly. As a result, we have
  $
    &norm(W_(L:1) W_(L:1)^top - W^L_k (W^L_k)^top)^2 / norm(W_k^L (W_k^L)^top)^2\
    =& (sum_i (product_l (sigma_i + Delta_i^l)^2 - sigma_i^(2 L))^2) / (sum_i sigma_i^(4 L)) \
    =& (sum_i (sigma_i^(4L)) (product_l (sigma_i + Delta_i^l)^2 - sigma_i^(2 L))^2 / (sigma_i^(4L))) / (sum_i sigma_i^(4 L)) \
    =& (sum_i sigma_i^(4L) (product_l (1 + Delta_i^l / sigma_i)^2 - 1)^2) / (sum_i sigma_i^(4 L)) \
    =& (sum_i sigma_i^(4L) (product_l (1 + Delta_i^l / sigma_i)^2 - 1)^2) / (sum_i sigma_i^(4 L)) \
  $

  Therefore, for only marginally large singular values, the depth amplifies it exponentially.

  Note that although the large singular values have exponentially large weights, it own impact also decreases as the depth exponential. Assume $Delta_i^l$ are the same (say $Delta$), then we have
  $
    (product_l (1 + Delta_i^l / sigma_i)^2 - 1)^2 = ((1 + Delta / sigma_i)^(2 L) - 1)^2
  $

  Therefore, if the depth is too deep then we may have bad approximation of `one_singular` toward `vanilla`.
]


#attempt[
  When weights are initialized in balance, they result will be as previous.
  Therefore, we start from balance initialization and try to observe how terminals evolve #wrt shifts in initialization.
  Under gradient flow with suitable regularization, it is possible by interchanging derivatives #wrt time and derivatives #wrt initialization.

  $
    (dd W_2 W_1) / (dd W^0_(2, i j))
    =&  (dd integral_0^T (dd W_2 W_1) / (dd t) dd t) / (dd W^0_(2, i j))
    =&  integral_0^T   (dd^2 W_2 W_1) / (dd t dd W^0_(2, i j))  dd t\
    =&  integral_0^T (dd dot(W_2) W_1) / (dd W^0_(2, i j)) + (dd W_2 dot(W_1))/(dd W^0_(2, i j))  dd t\
    =&  integral_0^T (dd (1/n sum_s (partial loss_s (W_2, W_1))/(partial W_2)) W_1) / (dd W^0_(2, i j)) + (dd W_2 1/n sum_s (partial loss_s (W_2, W_1))/(partial W_1))/(dd W^0_(2, i j))  dd t\
    =& 1/n sum_s  integral_0^T (dd ((partial loss_s (W_2, W_1))/(partial W_2)) W_1) / (dd W^0_(2, i j)) + (dd W_2 (partial loss_s (W_2, W_1))/(partial W_1))/(dd W^0_(2, i j))  dd t\
    =& 1/n sum_s  integral_0^T (dd (partial loss_s) / (partial x_(2)) x_(s, 1)^top W_1) / (dd W^0_(2, i j)) + (dd W_2 (partial loss_s (W_2, W_1))/(partial x_1) x_(s, 0)^top)/(dd W^0_(2, i j))  dd t\
    =& 1/n sum_s  integral_0^T (dd (partial loss_s) / (partial x_(2)) x_(s, 0)^top W_1^top W_1) / (dd W^0_(2, i j)) + (dd W_2 W_2^top (partial loss_s )/(partial x_2) x_(s, 0)^top)/(dd W^0_(2, i j))  dd t\
    =& 1/n sum_s  integral_0^T (2 (W_2 W_1 x_(s,0) - y_s) x_(s, 0)^top W_1^top W_1) / (dd W^0_(2, i j)) + (dd W_2 W_2^top 2 (W_2 W_1 x_(s,0) - y_s) x_(s, 0)^top)/(dd W^0_(2, i j))  dd t\
    =& 2 dot 1/n sum_s  integral_0^T
        (dd W_2 W_1 x_(s,0) x_(s, 0)^top W_1^top W_1) / (dd W^0_(2, i j))
        - (dd y_s x_(s, 0)^top W_1^top W_1) / (dd W^0_(2, i j))
        + (dd W_2 W_2^top  W_2 W_1 x_(s,0) x_(s, 0)^top)/(dd W^0_(2, i j))
        - (dd W_2 W_2^top   y_s x_(s, 0)^top)/(dd W^0_(2, i j))
      dd t\
    #text[(Assuming whitened data)] \
    prop& 2 dot integral_0^T
        (dd W_2 W_1 W_1^top W_1) / (dd W^0_(2, i j))
        - (dd Phi W_1^top W_1) / (dd W^0_(2, i j))
        + (dd W_2 W_2^top  W_2 W_1)/(dd W^0_(2, i j))
        - (dd W_2 W_2^top Phi)/(dd W^0_(2, i j))
      dd t\
  $

]

#lemma[
  Assume $Sigma$ is a non-negative diagonal matrix. Let $Delta$ be a real symmetric matrix to be optimized under the constraint of holding the same set of singular values ${delta_i}$. Then for $L in nats^+$, we have
  $
    norm((Sigma + Delta)^L - Sigma^L)^2 <= norm((Sigma + diagonal(vec(delta)))^L - Sigma^L)^2
  $
  that takes its maximum when $Delta$ is also diagonal with ${delta_i}$ reside in its diagonal in an descending order.


]
#proof[

  $
    norm((Sigma + Delta)^L - Sigma^L)^2
    =&  norm(sum_(vec(a) in {0, 1}^L: vec(a) != vec(0)) product_(i=1)^L A_(a_i))^2 quad quad (A_0 := Sigma, A_1 := Delta)\
    =&  trace((sum_(vec(a) in {0, 1}^L: vec(a) != vec(0)) product_(i=1)^L A_(a_i))^top (sum_(vec(b) in {0, 1}^L: vec(b) != vec(0)) product_(j=1)^L A_(b_j)))\
    =&  trace((sum_(vec(a) in {0, 1}^L: vec(a) != vec(0)) product_(i=1)^L A_(a_i)) (sum_(vec(b) in {0, 1}^L: vec(b) != vec(0)) product_(j=1)^L A_(b_j))) quad quad (#text[Symmetry of $Sigma, Delta$ and ${vec(a) in {0, 1}^L: vec(a) != vec(0)}$])\
    =&  trace(sum_(vec(a) != 0) sum_(vec(b) != 0) product_(i=1)^L A_(a_i) product_(j=1)^L A_(b_j))
    =  sum_(vec(a) != 0) sum_(vec(b) != 0) trace( product_(i=1)^L A_(a_i) product_(j=1)^L A_(b_j))\

  $
  According to #link("https://math.stackexchange.com/a/2451997"), trace is upperbounded by nuclear norm, #ie the sum of singular values. Therefore, we have
  $
    norm((Sigma + Delta)^L - Sigma^L)^2
    <=& sum_(vec(a) != 0) sum_(vec(b) != 0) norm( product_(i=1)^L A_(a_i) product_(j=1)^L A_(b_j))_*
    =& sum_(vec(a) != 0) sum_(vec(b) != 0) sum_(k) sigma_k (product_(i=1)^L A_(a_i) product_(j=1)^L A_(b_j))
  $

  According to P.342 of @marshall_inequalities_2011, we have
  $
    norm((Sigma + Delta)^L - Sigma^L)^2
    =& sum_(vec(a) != 0) sum_(vec(b) != 0) sum_(k) sigma_k (product_(i=1)^L A_(a_i) product_(j=1)^L A_(b_j))
    <= sum_(vec(a) != 0) sum_(vec(b) != 0) sum_(k) product_(i=1)^L sigma_k (A_(a_i)) product_(j=1)^L sigma_k (A_(b_j))\
    <=& sum_(k) (sum_(vec(a) != 0)  product_(i=1)^L sigma_k (A_(a_i)))^2
    =  sum_k ((sigma_k (Sigma) + delta_k)^L - sigma_k^L (Sigma))^2 \
    =&  norm((Sigma + diagonal(vec(delta)))^L - Sigma^L)^2
  $



]

Empirically, the above lemma leads to $2.5+$ relative difference during $trace((W_1^top W_1)^5) -> trace((W_0 W_0^top)^5)$.
This is because the above lemma fully ignores the alignment and misalignment due to $Delta$'s eigenvectors. Therefore, we try to extend it in order to consider the alignment.

#lemma[
  Assume $Sigma$ is a non-negative diagonal matrix and let $Delta$ be a real diagonal matrix. Let $V = e^(X)$ be an orthogonal matrix parameterized by skew-symmetric $X$. Then we have 
  $
    trace((Sigma + V Delta V^top)^L - Sigma^L) <= ?
  $
]
#proof[
  Let $V(t) := e^(t X)$. Since $e^(t X)$ has a good derivative $dd / (dd t) e^(t X) = X e^(t X) = e^(t X) X$, we proceed by integral.

  Let $R_L (t) := trace((Sigma + V(t) Delta V(t)^top)^L - Sigma^L)$, then we have
  $
    (partial R_L)/(partial V) =& 2 L dot  (Sigma + V Delta V^top)^(L-1) V Delta.
  $ 
  Therefore, we have
  $
    R_L
    =&  R_(L)(1) - R_(L)(0)
    = integral_0^1 (dd R_L) / (dd t) dd t
    =   integral_0^1 trace((partial R_L)/(partial V) times ((dd V) / (dd t))^top) dd t\
    =&   trace( integral_0^1 (partial R_L)/(partial V) times ((dd V^top) / (dd t)) dd t).
  $
  As a result, we have
  $
    R_L / (2 L) 
    =trace( integral_0^1 (Sigma + V Delta V^top)^(L-1) V Delta times ((dd V^top) / (dd t)) dd t)\
    =trace( integral_0^1 (Sigma + V Delta V^top)^(L-1) V Delta dd V^top)\
  $
  According to $(A(t) B(t))' = A'(t) B(t) + A(t) B'(t)$, we have the following integration by parts:
  $
    R_L / (2 L) 
    =&  trace((Sigma + V Delta V^top)^(L-1) V Delta V^top |^1_0 - integral_0^1 (dd (Sigma + V Delta V^top)^(L-1) V Delta) / (dd t) times V^top  dd t)\
    =&  trace((Sigma + V Delta V^top)^(L-1) V Delta V^top - (Sigma + Delta)^(L-1) Delta ) - trace(integral_0^1 (dd (Sigma + V Delta V^top)^(L-1)) / (dd t) V Delta V^top  dd t + integral_0^1 (Sigma + V Delta V^top)^(L-1) (dd V) / (dd t) Delta times V^top  dd t)\
    =&  trace((Sigma + V Delta V^top)^(L-1) V Delta V^top - (Sigma + Delta)^(L-1) Delta ) - trace(integral_0^1 (dd (Sigma + V Delta V^top)^(L-1)) / (dd t) V Delta V^top  dd t + integral_0^1 V Delta (dd V^top) / (dd t) (Sigma + V Delta V^top)^(L-1)  dd t)\
    =&  trace((Sigma + V Delta V^top)^(L-1) V Delta V^top - (Sigma + Delta)^(L-1) Delta ) - trace(integral_0^1 (dd (Sigma + V Delta V^top)^(L-1)) / (dd t) V Delta V^top  dd t + integral_0^1 (Sigma + V Delta V^top)^(L-1) V Delta (dd V^top) / (dd t)  dd t)\
    =&  trace((Sigma + V Delta V^top)^(L-1) V Delta V^top - (Sigma + Delta)^(L-1) Delta ) - trace(integral_0^1 (dd (Sigma + V Delta V^top)^(L-1)) / (dd t) V Delta V^top  dd t) - R_L / (2L)\
  $
]

The above style of analyses seem unsuitable for extremely deep networks. Looking at very deep networks may leads to some "regularization" in analyses, avoids misleading and saves efforts.
But first we need to confirm in deep networks, balancedness is still unnecessary.

= Symmetries and Conserved Quantities

We intend to use CQs to simplify the the products without exact neighbour balancedness.
As quadratic CQs, the approximate neighbour balancedness can handle the products to some extents, but induces an exponential number of residual terms, leading to loose bounds. 
The major reason is that the CQ is quadratic, #ie it replaces to weights with another two weights, resulting in a lot of application of the conserved law.
We need a higher-ordered CQ to replace a lot of terms at once and thus reduce the number of residual terms.

Direct construction of CQs are very tedious.
A systematic construction is to use the symmetries @zhao_symmetries_2023.

== Extending the Results in @zhao_symmetries_2023

Unfortunately, the results in @zhao_symmetries_2023 only leads to quadratic CQs, which is exactly what we want to break through.
Fortunately, we can adapt their proof and extend their results to more CQs:
#lemma[
  Let $G$ be a continuous symmetry, #ie a Lie group of smooth transforms of parameters that leave the empirical loss unchanged.
  Let $c: tau in (-epsilon, +epsilon) |-> g in G$ be a smooth curve onto $G$ that passes the identity $e = c(0)$ at $tau = 0$.
  Let the network be trained by gradient flow.
  Assume $f(theta) := (partial (c(tau) dot theta)) / (partial tau)$ is a conservative vector field with $theta$ as the coordinate.
  Then we have a conserved quantity
  $
    integral_0^1 inner(f(r theta), theta) dd r  + C.
  $
  If the domain of parameters are connected and simply connected, and $c$ is jointly smooth to $tau$ and $theta$, then a sufficient condition for $f$ to be conservative is that for any $g in G$, $theta |-> g dot theta$ is a conservative field. This sufficient condition does not generally hold, #eg when $G$ is $"SO"(n)$.
]
#proof[
  In the language of differentials, we have
  $
    dd Loss_theta (dd (c(dot) dot theta)_0 (partial/(partial tau)))
    =& dd (Loss compose (c(dot) dot theta))_0 (partial/(partial tau) |_0) & (#text[Chain rule between smooth maps of manifolds])\
    =& partial/ (partial tau) |_0 (· compose Loss compose (c(dot) dot theta)) & (#text[Definition of differential])\
    =& (dd (· compose Loss compose (c(dot) dot theta) compose id^(-1)))/(dd tau) & (#text[Definition of derivation])\
    =& (dd (· compose Loss (c(dot) dot theta) compose id^(-1)))/(dd tau) \
    =& (dd (· compose Loss (theta) compose id^(-1)))/(dd tau) = 0.
  $

  In the language of Jacobians, this translate to
  $
    inner(nabla Loss, (partial c(tau) dot theta)/(partial tau)) = 0.
  $
  In Gradient Flow, we have $dot(theta) = nabla Loss$ and 
  $
    inner(dot(theta), (partial c(tau) dot theta)/(partial tau)) = 0.
  $

  Now let $Q = C + integral_0^1 inner((partial (c(tau) dot (r theta))) / (partial tau), theta) dd r  $ be the potential corresponding to the (gradient) vector field $(partial c(tau) dot theta)/(partial tau)$.
  Then we have $nabla Q = (partial c(tau) dot theta)/(partial tau)$ so that
  $
    inner(dot(theta), nabla Q) = 0.
  $
  Therefore, the change of $Q$
  $
    (dd Q) / (dd t) = nabla Q^top (dd theta) / (dd t) = inner(dot(theta), nabla Q) = 0.
  $
] 

== CQ Gradients

The construction from symmetry seems still complicated.
Moreover, @marcotte_abide_nodate finds (theoretically for 2-layers and empirically for deeper networks) that balanced CQs form a group of maximal independent CQs.
As a result, no more CQs can be found.
Nevertheless, we can composite balanced CQs to form more CQs.

@marcotte_abide_nodate's key construction is CQ subspace: the linear space spanned by the gradients of CQs.
We believe the gradients of CQs are more important. This is because these directions are orthogonal to all possible loss gradients: $inner(nabla h, nabla Loss) = inner(nabla h, dot(theta)) = 0$.
CQ gradients are even more powerful because if we let it intervene the derivatives of the desired properties, then gradient flow will somehow ignore their higher-order infinitesimal non-linearity:
$
  R(T) - R(0)
  =& integral_0^T nabla R^top times dot(theta) dd t \ 
  =& integral_0^T (nabla R^top+ sum_i a_i (theta) times nabla h_i (theta)^top) times dot(theta) dd t\
  =& integral_0^T nabla r^top times dot(theta) dd t \ 
  =& r(T) - r(0)
$
where $R$ is some desired property while $r$ is some simplification of $R$. Note that coefficient $a_i (theta)$ can depend on $theta$ to any degree, empowering us to replace a lot of components in $nabla R$.

== Giving up CQs

Symmetries and potential CQs are doomed. This is because we must face the most simple situation, where only pure balancedness is involved: Only the $(i, i+1)$-th layers are approximately balanced while all other layers are perfectly balanced. In this case, we must face the exponential number of residual terms, leading to loose bounds.

We believe the extended von Neumann's trace inequality (P342 of @marshall_inequalities_2011)
$
  trace(A_(1: N)) <= norm(A_(1:N))_* = sum_i sigma_i (A_(1:N)) <= sum_i product_j sigma_i(A_j)
$
is the correct way to simplify the residual terms.
With singular value products, we can recover commutativity and apply the binomial theorem. 

== Finer Characterization of Signal Space

We wonder what is the characterization of the rise in the spectrum after training.
To this end, consider the two-layer configuration under gradient flow:
$
  dot(W_2) = - nabla Loss times W_1^top = - (W_2 W_1 - Phi) W_1^top = Phi W_1^top - W_2 W_1 W_1^top\
  dot(W_1)^top = - nabla Loss^top times W_2 = - (W_2 W_1 - Phi)^top W_2 = Phi^top W_2 - W_1^top W_2^top W_2. 
$
We focus on initial behaviours by assuming $W_1 W_1^top, W_2^top W_2 << Phi$ and focus on
$
  dot(W_2) approx Phi W_1^top\
  dot(W_1)^top approx Phi^top W_2
$
or equivalently
$
  (dd vectorize(W_2))/(dd t) = vectorize(Phi W_1^top I) = (I^top kronecker Phi) vectorize(W_1^top),\
  (dd vectorize(W_1^top))/(dd t) = vectorize(Phi^top W_2 I) = (I^top kronecker Phi^top) vectorize(W_2),
$
or
$
  (dd mat(vectorize(W_2); vectorize(W_1^top))) / (dd t) = mat(0, I kronecker Phi; I kronecker Phi^top, 0) mat(vectorize(W_2); vectorize(W_1^top)),
$
whose solution is
$
  mat(vectorize(W_2); vectorize(W_1^top)) 
  =& exp(t dot mat(0, I kronecker Phi; I kronecker Phi^top, 0)) mat(vectorize(W_2); vectorize(W_1^top)) |_0\
  =& sum_(i=0)^infinity 1/(i !) mat(0, I kronecker t Phi; I kronecker t Phi^top, 0)^i mat(vectorize(W_2); vectorize(W_1^top)) |_0\
  =& (sum_(i=0)^infinity 1/((2i) !) mat(((I kronecker t Phi)(I kronecker t Phi^top))^(i), 0; 0, ((I kronecker t Phi^top)(I kronecker t Phi))^(i)) + sum_(i=0)^infinity 1/((2 i + 1) !) mat(0, ((I kronecker t Phi)(I kronecker t Phi^top))^(i) (I kronecker t Phi); ((I kronecker t Phi^top)(I kronecker t Phi))^(i) (I kronecker Phi^top), 0) mat(vectorize(W_2); vectorize(W_1^top)) |_0\
  =& ( mat(I kronecker U_Phi cosh(t Lambda_sqrt(Phi Phi^top)) U_Phi^top, 0; 0, I kronecker V_Phi cosh(t Lambda_sqrt(Phi^top Phi)) V_Phi^top) +  mat(0, I kronecker U_Phi sinh(t Sigma_Phi) V_Phi^top; I kronecker V_Phi sinh(t Sigma_Phi^top) U_Phi^top, 0)) mat(vectorize(W_2); vectorize(W_1^top)) |_0.
$
As a result, we have
$
  W_2 = U_Phi cosh(t Lambda_sqrt(Phi Phi^top)) U_Phi^top W_2 |_0 + U_Phi sinh(t Sigma_Phi) V_Phi^top W_1 |_0^top,\
  W_1^top = V_Phi cosh(t Lambda_sqrt(Phi^top Phi)) V_Phi^top W_1^top |_0 + V_Phi sinh(t Sigma_Phi^top) U_Phi^top W_2 |_0.
$
This suggests some distortion (through $Phi$) and mixing.
At the end (if $Phi$ is suitably selected such that $W_1 W_1^top, W_2 W_2^top << Phi$ still holds), then $W_2$ and $W_1$ will eventually become asymptotically identical as $tanh := sinh / cosh -> 1$.

= Geometrical Series in DLN Training

== Freezing One Weight

Consider the following illustrative example: the target matrix is diagonal $I$ and DLN $U V$ has two layers of the same shape.

It is easy to see that the gradient #wrt $U$ stays the same whether $V$ is frozen or not. Therefore, we freeze $U$ to see how $V$ affects its evolution.
$
  (partial Loss) / (partial U) = (U V - I) V^top.
$
Assuming $V$ is full-rank, we have $U = V^(-1)$ eventually. It is notable that inversion implies alignment:
$
  V^(-1) = V_V Sigma_V^(-1) U_V^top.
$ 
Therefore, if we freeze $V$, $U$ tends to auto-align with $V$!

To obtains similar results for gradient descent, we need to unfreeze $V$. 


We check gradient flow first:
$
  dot(U) = - (U V - I) V^top = - U V V^top + V^top.
$
#detail[
  This is a linear heterogeneous ODE 
  $
    dot(x) = A x + b
  $
  with $x <-> vectorize(U)$. Its solution can be given by padding $w <-> mat(x; 1)$ and obtaining
  $
    dot(w) = mat(A x + b; 0) = mat(A, b; 0, 0) mat(x; 1) = mat(A, b; 0, 0) w
  $
  and 
  $
  w = exp(t mat(A, b; 0, 0)) w_0 = exp(t mat(A, b; 0, 0)) mat(x_0; 1)
  $
  It can be easily checked inductively that for $k >= 1$
  $
    mat(A, b; 0, 0)^k = mat(A^k, A^(k-1) b; 0, 0)
  $
  and we have
  $
    x 
    =& x_0 + sum_(k=1)^infinity t^k/(k!) (A^k x_0 + A^(k-1) b) \ 
    =& exp(t A) x_0 + A^(-1) (exp(t A) - I) b\
  $
  given that $A$ is invertible.

  Now bring back $U$: $x = vectorize(U)$ and
  $
    vectorize(- U V V^top) = vectorize(I times U times (-V V^top)) = ((-V V^top)^top kronecker I) vectorize(U) = ((-V V^top) kronecker I) x
  $
  Therefore, we have $A = (-V V^top) kronecker I$ and $b = vectorize(V^top)$. As a result, $A$ is invertible $<==> 0 != det(A) = det(-V V^top)^(dim V) det(I)^(dim V) <==> det(V) != 0 <==>$ $V$ is invertible.
  Also , we have
  $
    vectorize(U) 
    =& exp(t (-V V^top) kronecker I) vectorize(U_0) + ((-V V^top) kronecker I)^(-1) (exp(t (-V V^top) kronecker I) - I) vectorize(V^top).
  $
  Since
  $
    exp(t (-V V^top) kronecker I) 
    = sum_(k=0)^infinity 1/(k!) ((-t V V^top) kronecker I)^k
    = sum_(k=0)^infinity 1/(k!) (-t V V^top)^k kronecker I^k
    = exp(- t V V^top) kronecker I,
  $
  we have
  $
    vectorize(U) 
    =& (exp(- t V V^top) kronecker I) vectorize(U_0) + ((-V V^top)^(-1) kronecker I) (exp((-t V V^top)) kronecker I - I) vectorize(V^top)\
    =& (exp(- t V V^top) kronecker I) vectorize(U_0) + ((V V^top)^(-1) kronecker I) (I kronecker I - exp((-t V V^top)) kronecker I) vectorize(V^top)\
    =& (exp(- t V V^top) kronecker I) vectorize(U_0) + ((V V^top)^(-1) kronecker I)  vectorize(V^top) - (((V V^top)^(-1) exp((-t V V^top))) kronecker I) vectorize(V^top)\
  $
  and thus
  $
    U 
    =& U_0 exp(- t V V^top)  + V^top (V V^top)^(-1) (I - exp(-t V V^top)) \
    =& U_0 exp(- t V V^top)  + V^(-1) (I - exp(-t V V^top)) \
    =& (U_0 - V^(-1)) exp(- t V V^top) + V^(-1)\
  $
  Sanity check: As $t -> infinity$, we have $U -> V^(-1)$
]
After guessing the similar dynamic of $V$ given frozen $V$, we can approximate gradient descent as a "gradient flow descent"
$
  U_(t+1) = (U_t - V_t^(-1))exp(-eta V_t V_t^top) + V_t^(-1) approx (U_t - V_t^(-1))(I - eta V_t V_t^top) + V_t^(-1) = underbrace(U_t - eta (U_t - V_t^(-1)) V_t V_t^top, "exactly gradient descent")\
  V_(t+1) = exp(-eta U_t^top U_t) (V_t - U_t^(-1)) + U_t^(-1) approx (I - eta U_t^top U_t) (V_t - U_t^(-1)) + U_(t)^(-1) = underbrace(V_t - eta U_t^top U_t (V_t - U_t^(-1)), "exactly gradient descent")\
$

As a result, we have
$
  U_(t+1) - V_(t+1)^(-1) approx U_(t+1) - V_t = (U_t - V_t^(-1))(I - eta V_t V_t^top),
$
and
$
  V_(V_t)^top U_(t+1) U_(V_t) - Sigma_(V_t)^(-1) = (V_(V_t)^top U_(t) U_(V_t) - Sigma_t^(-1)) (I - eta Sigma_(V_t)^2)
$
Noting that $Sigma_(V_t)^(-1)$ is diagonal, we find the directional misalignment represented by the off-diagonal elements in $V_(V_t)^top U_(t+1) U_(V_t)$ decays exponentially, if we can bound the change between $V_(V_t), U_(V_t)$ and $V_(V_(t+1)), U_(V_(t+1))$.

=== Change of Singular Vectors

#let offDiagonals = $(vec(1) vec(1)^top - I)$

To show that misalignment decays exponentially, we only need to check the norm of off-diagonal elements in $V_(V_(t+1))^top U_(t+1) U_(V_(t+1))$, #ie $Sigma_(V_t)^(-1)$ is not involved but only controls the off-diagonal elements of $V_(V_t)^top U_(t+1) U_(V_t)$. 
Note that the operator $(dot) hadamard I$ filters the diagonal elements while the operator $(dot) hadamard (vec(1) vec(1)^top - I)$ filters off diagonal elements.
Therefore, we need to compare
$
  norm((V_(V_(t+1))^top U_(t+1) U_(V_(t+1))) hadamard offDiagonals)_F^2 - norm((V_(V_(t))^top U_(t+1) U_(V_(t))) hadamard offDiagonals)_F^2
$
Since
$
  norm((V_(V_(t+1))^top U_(t+1) U_(V_(t+1))) hadamard offDiagonals)^2 + norm((V_(V_(t+1))^top U_(t+1) U_(V_(t+1))) hadamard I)^2 
  =norm(V_(V_(t+1))^top U_(t+1) U_(V_(t+1)))_F^2
  =norm(V_(V_(t))^top U_(t+1) U_(V_(t)))_F^2
  =norm((V_(V_(t))^top U_(t+1) U_(V_(t))) hadamard offDiagonals)^2 + norm((V_(V_(t))^top U_(t+1) U_(V_(t))) hadamard I)^2,
$
it is equivalent to compare
$
  norm((V_(V_(t+1))^top U_(t+1) U_(V_(t+1))) hadamard I)_F^2 - norm((V_(V_(t))^top U_(t+1) U_(V_(t))) hadamard I)_F^2
  =norm((underbrace(V_(V_(t+1))^top V_(V_(t)), #text[$L$, orthogonal]) underbrace(V_(V_(t))^top  U_(t+1) U_(V_(t)), "operant") underbrace(U_(V_t)^top U_(V_(t+1)), #text[$R$, orthogonal])) underbrace(hadamard I, "filter of diagonals"))_F^2 - norm(underbrace((V_(V_(t))^top U_(t+1) U_(V_(t))), "operant") underbrace(hadamard I, "filter of diagonals"))_F^2
$
We can vectorize the operant $V_(V_(t))^top  U_(t+1) U_(V_(t))$ and make operators matrices
$
  A = L^top kronecker R, B = diagonal(vectorize(I)) = diagonal(E_i)_i,
$
where $E_i$ is the diagonal matrix with only the $i$-th diagonal being $1$. It is noticeable that $A$ is orthogonal and $B^k = B$.
Then the difference of interest can be rewritten as 
$
  abs(norm(B A x)_F^2 - norm(B x)_F^2)
  =& abs(x^top (A^top B^top B A - B^top B) x) = abs(x^top (A^top B A - B) x) <= norm(U_(t+1))_F^2 dot norm(A^top B A - B)_sigma.
$
Since $A$ is orthogonal, we have
$
  norm(A^top B A - B)_sigma
  =&  norm(B A - A B)_sigma
  = norm([B, A])_sigma
$
Let $cal(C) := {C: [B, C] = 0}$ be the linear space of matrices that commute with $B$.
Then the above spectral norm equal to the commutator norm between $B$ and the residual of $A$ after excluding projections onto $cal(C)$.
Let $A_(perp, cal(C))$ denote such residual, then we have
$
  norm(A^top B A - B)_sigma
  =& norm([B, A_(perp, cal(C))])_sigma
  =  norm(B A_(perp, cal(C)) - A_(perp, cal(C)) B)_sigma\
  <=& norm(B A_(perp, cal(C)))_sigma + norm(A_(perp, cal(C)) B)_sigma\
  <=& norm(B)_sigma norm(A_(perp, cal(C)))_sigma + norm(A_(perp, cal(C)))_sigma norm(B)_sigma\
  =& 2 norm(A_(perp, cal(C)))_sigma
$
It can be verified that (at least a subset of) $cal(C)$ can be described by the equation
$
  C hadamard (vec(1) vectorize(I)^top "xor" vectorize(I) vec(1)^top) = 0,
$
#TODO[
  Make the bound tighter.
]
Obviously $I in subset.eq cal(C)$ and thus 
$
  norm(A^top B A - B)_sigma <= 2 norm(A - I)_sigma.
$

Now we turn to $norm(A - I)_sigma = norm(L^top kronecker R - I kronecker I)_sigma = norm((L^top - I) kronecker R + I kronecker (R - I))$. Therefore, we have
$
  norm(A - I)_sigma
  <=& norm((L^top - I) kronecker R)_sigma  + norm(I kronecker (R - I))_sigma\
  <=& norm(L - I)_sigma norm(R)_sigma + norm(I)_sigma norm(R - I)_sigma\
  =& norm(L-I)_sigma + norm(R - I)_sigma,
$
where $norm(L-I)_sigma$ and $norm(R-I)_sigma$ measure the singular mismatch due to update to $V$.

Now we need to bound $norm(L-I)_sigma$ and $norm(R-I)_sigma$.

As mentioned in Perturbation Theory @stewart_perturbation_1998, the main difficulty in bounding the change of singular vector is that when singular values are close, they are very sensitive to perturbations.
Unfortunately, this exactly happens when training $U V$, considering the signal is uniform and $V$ will have very close singular values at the end of the training.
However, in this case, any base will induce a group of effective singular vectors. Maybe we should seek some intermediate common singular vectors to *approximately* diagonalize $U_t$ and $V_t$ at the same time.

=== Non-Uniform Signal

Now we extend to situation where the target is diagonal $Sigma$. The update rule to $U$ is
$
  (partial Loss) / (partial U) = (U V - Sigma) V^top,
$
and $U$ eventually becomes $U = V^(-1) Sigma$.
The gradient flow to $U$ is
$
  dot(U) = - (U V - Sigma) V^top = - U V V^top + Sigma V^top.
$
#detail[
  $dot(x) = A x + b$ leads to
  $
    x 
    =& x_0 + sum_(k=1)^infinity t^k/(k!) (A^k x_0 + A^(k-1) b) \ 
    =& exp(t A) x_0 + A^(-1) (exp(t A) - I) b\
  $
  given that $A$ is invertible.

  Now bring back $U$: we have $x = vectorize(U)$, $A = (-V V^top) kronecker I$ and $b = vectorize(Sigma V^top)$. 
  Also , we have
  $
    vectorize(U) 
    =& exp(t (-V V^top) kronecker I) vectorize(U_0) + ((-V V^top) kronecker I)^(-1) (exp(t (-V V^top) kronecker I) - I) vectorize(Sigma V^top).
  $
  Since
  $
    exp(t (-V V^top) kronecker I) 
    = sum_(k=0)^infinity 1/(k!) ((-t V V^top) kronecker I)^k
    = sum_(k=0)^infinity 1/(k!) (-t V V^top)^k kronecker I^k
    = exp(- t V V^top) kronecker I,
  $
  we have
  $
    vectorize(U) 
    =& (exp(- t V V^top) kronecker I) vectorize(U_0) + ((-V V^top)^(-1) kronecker I) (exp((-t V V^top)) kronecker I - I) vectorize(Sigma V^top)\
    =& (exp(- t V V^top) kronecker I) vectorize(U_0) + ((V V^top)^(-1) kronecker I) (I kronecker I - exp((-t V V^top)) kronecker I) vectorize(Sigma V^top)\
    =& (exp(- t V V^top) kronecker I) vectorize(U_0) + ((V V^top)^(-1) kronecker I)  vectorize(Sigma V^top) - (((V V^top)^(-1) exp((-t V V^top))) kronecker I) vectorize(Sigma V^top)\
  $
  and thus
  $
    U 
    =& U_0 exp(- t V V^top)  + Sigma V^top (V V^top)^(-1) (I - exp(-t V V^top)) \
    =& U_0 exp(- t V V^top)  + Sigma V^(-1) (I - exp(-t V V^top)) \
    =& (U_0 - Sigma V^(-1)) exp(- t V V^top) + Sigma V^(-1)\
  $
  Sanity check: As $t -> infinity$, we have $U -> Sigma V^(-1)$.
]

Gradient flow descent and the corresponding decomposition of gradient descent is
$
  U_(t+1) = (U_t - Sigma V_t^(-1))exp(-eta V_t V_t^top) + Sigma V_t^(-1) approx (U_t - Sigma V_t^(-1))(I - eta V_t V_t^top) + Sigma V_t^(-1) = underbrace(U_t - eta (U_t - Sigma V_t^(-1)) V_t V_t^top, "exactly gradient descent")\
  V_(t+1) = exp(-eta U_t^top U_t) (V_t - U_t^(-1) Sigma) + U_t^(-1) Sigma approx (I - eta U_t^top U_t) (V_t - U_t^(-1) Sigma) + U_(t)^(-1) Sigma = underbrace(V_t - eta U_t^top U_t (V_t - U_t^(-1)Sigma), "exactly gradient descent")\
$

As a result, we have
$
  U_(t+1) - Sigma V_(t+1)^(-1) approx U_(t+1) - Sigma V_t^(-1) = (U_t - Sigma V_t^(-1))(I - eta V_t V_t^top),
$

#TODO[
  Unfortunately, the above alignment seems to require uniform signal, #ie the nonzero component of the target matrix is isotropic. If the non-zero singular values of $Phi$ is not uniform, then we cannot diagonalize $Sigma V_(t)^(-1)$ and $V_t V_t^top$ at the same time. 

  Optional solution: Letting $tilde(V)_t = V_t Sigma^(-1)$, then we have
  $
    U_(t+1) - Sigma V_t^(-1) 
    = (U_t - tilde(V)_t^(-1))(I - eta V_t V_t^top)
    = (U_t - tilde(V)_t^(-1))((I - eta tilde(V)_t tilde(V)_t^top) + eta (tilde(V)_t tilde(V)_t^top - V_t V_t^top))
  $
  and bounding $eta (tilde(V)_t tilde(V)_t^top - V_t V_t^top)$ may leads to a solution.
  We need some experiments to determine whether this is a good idea for highly non-uniform signals.
]

=== Really Deep DLNs




/*
  = Similarity-aware Alignment for MSE

  == Data Transformation

  #let specialOrthogonal(d) = $"SO"(#d)$
  #let makeDiagonal = "Diag"

  We want to transform old task data $X$ into new task in a manner where we can smoothly interpolate between fully randomness and identity.
  Reflect must be expelled because intuitively, there must be a moment between reflected transformation and identity where the reflect is gone. Therefore, we restrict the transformation to be in $specialOrthogonal(dim input)$.

  #assumption[
    Input data has even dimension.
  ]

  Since every even-order special orthogonal matrix $S$ can be block diagonalizable, #ie, there exists orthogonal matrix $Q$ and block diagonal matrix $D$ such that $S = Q D Q^top$ and $D$'s diagonal blocks are $2 times 2$ rotation matrices, for the fully random case we can try to generate $S$ by first generating uniformly random orthogonal (not necessarily special orthogonal) $Q$, a lot of $R(theta_i)$ of uniformly random $theta_i in [-pi, pi]$, where
  $
    R(theta) := mat(cos(theta), -sin(theta); sin(theta), cos(theta)) = exp(theta mat(0, -1; 1, 0)),
  $
  and compute $D = makeDiagonal((R(theta_i))_i)$ and $S = Q D Q^top$.

  #let thetas = $vec(theta)$
  For the interpolation, we let $R(t, theta) := exp(t dot theta mat(0, -1; 1,0)) = mat(cos(t theta), -sin(t theta); sin(t theta), cos(t theta))$. Other components are similar. Therefore, we let $S(t, thetas):= Q D(t, thetas) Q^top$. As a result, when $t=1$, the transformation is fully random, and when $t=0$, the transformation is identity.

  This procedure indeed leads to special orthogonal matrices, because $S(t, thetas) S(t, thetas)^top = Q D(t, thetas) Q^top Q D(t, thetas)^top Q^top = I$ and $det(S(t, thetas)) = det(Q) det(D(t, thetas)) det(Q^top) = det(D(t, thetas)) = 1$.

  Now we compute several important quantities of the consequential random transformation.

  === Expectation

  Fix $t in [0, 1]$.

  $
    ex(p: S, S)
    =&  ex(p: thetas\, Q, Q D(t, thetas) Q^top)
    =   ex(p:Q, Q ex(p: thetas, D(t, thetas)) Q^top)
    =   ex(p:Q, Q makeDiagonal((ex(p: thetas, R(t, theta_i)))_i) Q^top)
    =   ex(p:Q, Q makeDiagonal((ex(p: thetas, R(t, theta)))_i) Q^top)\
    =&  ex(p:Q, Q makeDiagonal((1/(2pi) integral_(-pi)^pi R(t, theta) dd theta)_i) Q^top)
    =  ex(p:Q, Q makeDiagonal(((sin pi t)/(pi t) I)_i) Q^top)
    =  (sin pi t)/(pi t) dot I
  $

  === Uncentered Covariance of Columns

  Fix $t$. Select a column $i$.

  $
    ex(p: S, S_(dot, i) S_(dot, i)^top)
    =&  ex(p: thetas\, Q, (Q D(t, thetas) Q^top)_(dot, i) (Q D(t, thetas) Q^top)_(dot, i)^top)
    =   ex(p: thetas\, Q, (Q D(t, thetas) q_i) (Q D(t, thetas) q_i)^top),
  $
  where $q_i$ is the *column version* of the $i$-th row of $Q$.
  $
    ex(p: S, S_(dot, i) S_(dot, i)^top)
    =&  ex(p: thetas\, Q, (Q D(t, thetas) q_i) (Q D(t, thetas) q_i)^top)
    =&  ex(p: thetas\, Q, Q D(t, thetas) q_i q_i^top D(t, thetas)^top Q^top)
  $

  As a result, we have
  $
    ex(p: S, S_(dot, i) S_(dot, i)^top)_(a, b)
    =&  ex(p: thetas\, Q, q_a^top D(t, thetas) q_i q_i^top D(t, thetas)^top q_b)
  $

  ==== Off-Diagonal Elements

  First, assume $a != b$. Then at least one of them is $!= i$. Without loss of generality, assume that is $b$.
  Then, we have
  $
    ex(p: S, S_(dot, i) S_(dot, i)^top)_(a, b)
    =&  ex(p: thetas\, Q, q_a^top D(t, thetas) q_i q_i^top D(t, thetas)^top q_b)\
    =&  ex(p: thetas, ex(p: (q_a, q_i), q_a^top D(t, thetas) q_i q_i^top D(t, thetas)^top ex(p: q_b, q_b | q_a\, q_i)))
  $

  #assumption[Input dimension is $>2$.]

  Since $specialOrthogonal(dim x)$ is a group and $Q$ is sampled from the uniform distribution over it, then for any $P in specialOrthogonal(dim x)$, we have $distribution(Q) = distribution(Q times P)$. Specifically, select $P$ is almost identity except that the $b$-th diagonal element is $-1$. Then $distribution(Q) = distribution(Q times P)$, $distribution(Q mid q_a\, q_i) = distribution(P Q mid P^top q_a\, P^top q_i)$, and finally $distribution(q_b mid q_a\, q_i) = distribution(-q_b mid q_a\, q_i)$.
  As a result, $ex(p: q_b, q_b | q_a\, q_i) = 0$.

  Finally, off-diagonal elements are zero.

  ==== Diagonal Elements

  Now consider the diagonal elements. We have
  $
    ex(p: S, S_(dot, i) S_(dot, i)^top)_(a, a)
    =&  ex(p: thetas\, Q, q_a^top D(t, thetas) q_i q_i^top D(t, thetas)^top q_a).
  $

  ===== $a != i$

  Assume $a != i$ and $a' != i$. By a similar argument on the symmetry, we have $ex(p: S, S_(dot, i) S_(dot, i)^top)_(a, a) = ex(p: S, S_(dot, i) S_(dot, i)^top)_(a', a')$.

  Since $trace(ex(p: S, S_(dot, i) S_(dot, i)^top)) = ex(trace(S_(dot, i)^top S_(dot, i))) = ex(norm(S_(dot, i)^top)) = 1$ by orthogonality, we only need to calculate the diagonal element with $a = i$ and then subtract it from $1$ and amortize to other diagonal elements.

  ===== $a = i$

  Assume $a = i$. Now we focus on
  $
    ex(p: S, S_(dot, i) S_(dot, i)^top)_(i, i)
    =&  ex(p: thetas\, Q, q_i^top D(t, thetas) q_i q_i^top D(t, thetas)^top q_i)\
    =&  ex(p: thetas\, Q, sum_(k=1)^((floor((dim input) /2)) q_(i, k)^top R(t, theta_k) q_(i, k)) (sum_k q_(i, k)^top R(t, theta_k)^top q_(i, k) ))\
    =&  ex(p: thetas\, Q, (sum_(k=1)^(floor((dim input) /2)) q_(i, k)^top R(t, theta_k) q_(i, k)) (sum_k q_(i, k)^top R(t, -theta_k) q_(i, k) )),
  $
  where $q_i$ is partitioned into $2 times 1$ segments and $q_(i, k)$ indicates the $k$-th segment.

  Inner product $q_(i, k)^top R(t, theta_k) q_(i, k)$ is exactly the self inner product after rotation of $t dot theta_k$, which is simply $norm(q_(i, k))^2 cos t theta_k$. As a result, we have
  $

    ex(p: S, S_(dot, i) S_(dot, i)^top)_(i, i)
    =&  ex(p: thetas\, Q, (sum_(k)  norm(q_(i, k))^2 cos t theta_k) (sum_(k)  norm(q_(i, k))^2 cos (-t theta_k)))
    =  ex(p: thetas\, Q, (sum_(k)  norm(q_(i, k))^2 cos t theta_k) (sum_(k)  norm(q_(i, k))^2 cos (t theta_k)))\
    =&  ex(p: thetas\, Q, sum_(k)  norm(q_(i, k))^4 cos^2 t theta_k + sum_(k, l) norm(q_(i, k))^2 dot norm(q_(i, l))^2 dot cos(t theta_k) dot cos(t theta_l))
    =  ex(p: Q, 1/4 (2 + (sin(2 pi t)) / (pi t)) sum_(k)  norm(q_(i, k))^4  + (sin(pi t)/(pi t))^2 sum_(k, l) norm(q_(i, k))^2 dot norm(q_(i, l))^2)\
    =&  ex(p: Q, 1/4 (2 + (sin(2 pi t)) / (pi t)) sum_(k)  norm(q_(i, k))^4 -  (sin(pi t)/(pi t))^2 sum_k norm(q_(i, k))^4 + (sin(pi t)/(pi t))^2 sum_k norm(q_(i, k))^4  + (sin(pi t)/(pi t))^2 sum_(k, l) norm(q_(i, k))^2 dot norm(q_(i, l))^2)\
    =&  ex(p: Q, (1/4 (2 + (sin(2 pi t)) / (pi t)) - (sin(pi t)/(pi t))^2) sum_(k)  norm(q_(i, k))^4 + (sin(pi t)/(pi t))^2 (sum_k norm(q_(i, k))^2)^2 )\
    =&  ex(p: Q, (1/4 (2 + (sin(2 pi t)) / (pi t)) - (sin(pi t)/(pi t))^2) sum_(k)  norm(q_(i, k))^4 + (sin(pi t)/(pi t))^2)\
    =&   (1/2 + 1/16 cos^2 (pi t) - (sin(pi t) / (pi t) - 1/4 cos(pi t))^2)  sum_(k) ex(p: Q, norm(q_(i, k))^4) + (sin(pi t)/(pi t))^2\
  $

  If we focus on $q_(i)$, then it will be uniformly distributed on the unit sphere surface. Therefore, $ex(p: Q, norm(q_(i, k))^4)$ will be the forth moment of the length of the random unit vector's projection on to a 2-dimensional subspace.
  Since the forth moment of lengths only cares about lengths instead of directions, we try to remove this degree of of freedom. To this end, consider the uniform random vector is generated by normalized Gaussian: Let $G ~ cal(N)(0, I)$, then $q = G/norm(G)$. Therefore, we have
  $
    p(x_1, x_2) =& p(G_1/norm(G), G_2/norm(G)),
    p(sqrt(x_1^2 + x_2^2)) = p(sqrt(G_1^2 + G_2^2)/norm(G))
  $


*/

$
  "gen"(mu^n, P_(W|S)) <= sqrt((2 R^2\/n) dot I(W; S)) := ((2 R^2\/n) dot ex(p: S \~ mu^n, "KL"(P_(W|S) parallel P_W)))^(1/2)
$

== DLN Auto-Alignment as A Control System

Auto-\* can be seen as a control system, such as negative feedback control system toward some stable point.
Indeed, the perfectly aligned weights are closed to gradient descent update and such regions may be somehow attractive.

Then we can try some control-theoretical style analysis.
Specifically, we study how fast the system bring itself back to the stable status.
Then we need some measure of the distance to the stable status.


=== Scalar Networks

Suppose we are training $a, b in reals$ under $norm(a b - 1)_F^2$ from small and positive initialization. 
In this case, the stable regions are defined by $a = b$. Some candidates for the distance include
- $(a - b)^p$: Unfortunately, this distance increases as $a, b$ scales up
- $(a/b - 1)^p$: Looking good
Then we have
$
  a_(t+1) =& a_t - eta underbrace((a_t b_t - 1), Delta_t) b_t = a_t - eta Delta_t b_t\
  b_(t+1) =& b_t - eta a_t underbrace((a_t b_t - 1), Delta_t) = b_t - eta_t a_t Delta_t\
$

Assuming $a b < 1$, then we have $a_t, b_t > 0$ through the training until $a b > 1$.
Under the assumptions that $a_0, b_0 > 0$, $a b - 1 = Delta < 0$, we have
$
  A_(t+1) := abs(a_(t+1) / b_(t+1) - 1)
  =&  abs((a_(t+1) - b_(t+1)) / b_(t+1))\
  =& abs(((a_t - eta Delta_t b_t)- (b_t - eta_t a_t Delta_t)) / (b_t - eta_t a_t Delta_t))\
  =& abs(((1 + eta Delta_t)(a_t - b_t)) / ((1 - eta_t a_t/b_t Delta_t) b_t))\
  =& abs((1 + eta Delta_t) / (1 - eta_t a_t/b_t Delta_t)) dot abs((a_t - b_t) / b_t)\
  =& abs((1 + eta Delta_t) / (1 - eta_t a_t/b_t Delta_t)) dot A_t\
$ 
where $abs((1 + eta Delta_t) / (1 - eta_t a_t/b_t Delta_t)) < 1$ given $Delta_t < 0$ and $eta$ is suitably small.

==== Finer-Grained Analysis: Adaptive Control

Moreover, observe that if $A_t >> 1$ by having $a_t / b_t >> 1$, then we have the denominator $abs(1 - eta_t a_t / b_t Delta_t)$ will be very large, given that $Delta_t < 0$.
This indicates some adaptive negative feedback control: If the distance to the stable point is large, then the system will be more aggressive in bringing itself back to the stable point.
This adaptivity may be useful at the beginning of the training.
If $a_t / b_t << 1$, then we will have aggressive control in $B_t := |b_t / a_t - 1|$

==== Extended Analysis: When $sign(a_t) != sign(b_t)$

When $sign(a_t) != sign(b_t)$, we have $a_t / b_t < 0$ and 
$
  abs((1 + eta Delta_t) / (1 - eta_t a_t/b_t Delta_t))
  =& abs((1 - eta abs(Delta_t)) / (1 - eta_t abs(a_t/b_t) abs(Delta_t)))
$
If $abs(a_t / b_t) > 1$ (otherwise, study $B_t := abs(b_t / a_t - 1)$ instead of $A_t$), the ratio will be larger than $1$, indicating that the more misalignment.
This in fact is a good thing: Such misalignment will continue to increase, indicating that $abs(a_t) > abs(b_t)$ holds and the relative difference will continue to increase. At the same time, the optimization will try to decrease the negativity of $a_t b_t$ since the target $1 > 0$. Combined with the misalignment, $b_t$ with smaller magnitude will pushed to $0$ first, and with any luck its sign will be flipped and aligned with $a_t$. 
#strike[Such behaviour requires a suitably large learning rate.]
Such behaviour allows arbitrary learning rate. This is because $abs(a_t / b_t)$ will increase super-exponentially, until some point where $abs(a_t/b_t) dot eta_t dot underbrace(Delta_t, Theta(1)) > 1$ and the sign of $b_t$ is flipped.

This autonomous sign flipping may be extended to matrix networks, explaining the spikes of the alignment found in experiments.

==== The Whole Story (Sketchy)

Under small learning rate and small initialization, the training of two-layer scalar networks can be decomposed into the following stages
+ Sign Auto-Alignment, Co-Decreasing: The sign of $a_t$ and $b_t$ are aligned. At the end, we have $a_t, b_t$ have the same sign with small magnitudes
  - During this stage, the alignment actually worsens
+ Co-Increasing:
  + Magnitude Auto-Alignment
  + Momentum-like Increasing 




=== Generalization to DLNs (under the Scalar Methodology)

A direct generalization is 
$
  A := norm(U V^(-top) - I).
$
Interestingly, this is somehow a "normalized" version of $norm(U - V^top)$. Such normalization can better expose the alignment of singular vectors of small singular values.


We try to duplicate the above scalar-version analyses to matrix DLNs.

Under gradient descent, we have
$
  U_(t+1) =& U_t - eta (U_t V_t - I) V_t^top = U_t - eta Delta_t V_t^top\
  V_(t+1) =& V_t - eta U_t^top (U_t V_t - I) = V_t - eta U_t^top Delta_t\
$

Then the pre-norm distance to the stable point is

$
  U_(t+1) V_(t+1)^(-top) - I
  =& (U_(t+1) - V_(t+1)^top) V_(t+1)^(-top)\
  =& ((U_t - eta Delta_t V_t^top) - (V_t - eta U_t^top Delta_t)^top) V_(t)^(-top) V_t^top V_(t+1)^(-top)\
  =& ((U_t - eta Delta_t V_t^top) - (V_t - eta U_t^top Delta_t)^top) V_(t)^(-top)  (V_(t+1)^top V_t^(-top))^(-1)\
  =& (U_t - eta Delta_t V_t^top - V_t^top + eta Delta_t^top U_t) V_(t)^(-top)  (V_(t)^(-1) (V_t - eta U_t^top Delta_t))^(-top)\
  =& (U_t V_(t)^(-top) - eta Delta_t  - I + eta Delta_t^top U_t V_(t)^(-top))   (V_(t)^(-1) (V_t - eta U_t^top Delta_t))^(-top)\
  =& (U_t V_(t)^(-top) - eta Delta_t  - I + eta Delta_t^top U_t V_(t)^(-top))   (I - eta V_(t)^(-1) U_t^top Delta_t)^(-top)\
  =& (U_t V_(t)^(-top) - eta Delta_t  - I + eta Delta_t^top U_t V_(t)^(-top))   (I - eta Delta_t^top U_t V_(t)^(-T))^(-1)\
  =& (U_t V_(t)^(-top) - eta Delta_t  - I + eta Delta_t^top U_t V_(t)^(-top))   (I - eta Delta_t^top U_t V_(t)^(-T))^(-1)\
  approx^(#text[Almost \ symmetric \ $Delta_t$?])&
    (I + eta Delta_t)(U_t V_(t)^(-top) - I)   (I - eta Delta_t^top U_t V_(t)^(-T))^(-1)
$

Under any reasonable matrix norm $norm(dot)_?$ such that $norm(A B)_? <= min(norm(A)_sigma dot norm(B)_?, norm(A)_? dot norm(B)_sigma)$, we have
$
  norm(A_(t+1))_? := norm(U_(t+1) V_(t+1)^(-top) - I)_?
  lt.approx ^#text[Almost \ symmetric \ $Delta_t$?] 
  & norm((I + eta Delta_t)(U_t V_(t)^(-top) - I)   (I - eta Delta_t^top U_t V_(t)^(-T))^(-1))_?\
  <=& norm(I + eta Delta_t)_sigma norm(A_t)_? norm((I - eta Delta_t^top U_t V_(t)^(-T))^(-1))_sigma\
$

Therefore, it is very tempting to exploit some kind of auto-symmetrization. 
Empirically, it indeed exists:
#empirical(title: [Auto-Symmetrization])[
  We measure the symmetric part $(X + X^top) / 2$ and the anti-symmetric part $(X - X^top)/2$ of $Delta = U_Phi^top U V V_Phi - k dot I$ in experiments. The dataset is a fully synthetic dataset with diagonal ground truth $Phi = k I$.
  
  Under large target scaling $k$ and large learning rate $eta$, the anti-symmetric part decreases. The symmetric part also decreases at a similar rate, but from a much larger initial value. 
  Therefore, the auto-symmetrization is passive and lazy.

  See #link("https://www.comet.com/embedded-panel/?chartId=eiWwEc&projectId=6aabe71908bf49b195acf9620e5aaa29&viewId=FsSesvf6585cNHLaMcGmK8C5L") at #link("https://www.comet.com/hellway/diagonal-regression/view/FsSesvf6585cNHLaMcGmK8C5L/panels")
]

==== Dynamics of $Delta^top U V^(-top)$ and $(I - eta Delta^top U V^(-top))^(-1)$

Under first-order approximation, we have
$
  (I - eta Delta_(t+1)^top U_(t+1) V_(t+1)^(-top))^(-1)
  =& I + eta Delta_(t+1)^top U_(t+1) V_(t+1)^(-top) + O(eta^2)\
  approx& I + eta Delta_(t+1)^top U_(t+1) V_(t+1)^(-top)\ 
  =& I + eta Delta_(t+1)^top U_(t+1) (V_t - eta U_t^top Delta_t)^(-top)\ 
  =& I + eta Delta_(t+1)^top U_(t+1) (V_t^top - eta Delta_t^top U_t )^(-1)\ 
  =& I + eta Delta_(t+1)^top U_(t+1) V_t^(-top) (I - eta Delta_t^top U_t V_t^(-top))^(-1)\ 
$

The dynamic of these turns seem to also rely on $U V^(-top)$.
We study the dynamics of this term in order to exploit its property and then prove some equivalence of denominator $>1$.
Inspired by the scalar case, we such property is ensured by the initial sign auto-alignment. Therefore, we turn to the initial dynamics of $U V^(-top)$ instead.

==== Sign Auto-Alignment

When transferred to matrix DLNs, the sign is generalized to some how alignment between singular vectors and we need a matrix version of "sign".

Eigenvalues may help because it has sign.
If the eigenvalues of the product $U V$ are all real, then the least eigenvalue may denote whether there are conflicts between singular vectors.
Unfortunately, the eigenvalues of $U V$ are not real in general.
Maybe we can simply take the real part? 
Empirically, this seems to work: When the least real part of the eigenvalues flips from negative to positive, the spikes disappear.

Maybe we should choose some natural and nice measure so that after the sign auto-alignment stage, there are some nice properties to use in later stages.
"No negatives in eigenvalues' real parts" seem very hard both to use and deduce.
We want to make $U V^(-top)$ somehow "positive definite" so that if $Delta$ is "negative" then $Delta^top U V^(-top)$ is also "negative", and $I - eta Delta^top U V^(-top)$ is somehow "$>1$". As a denominator, this implies a decreasing rate.
All real parts in eigenvalues are positive indeed reflects this intuition. 

PSD-ness defined by quadratic form seems a good candidate due to the following lemma:
#lemma[
  Let $M$ (not necessarily symmetric, Hermitan or normal) be a PSD matrix (#ie, $x^top M x >= 0$ for all $x$), then we have
  $
    norm((I + M)^(-1))_sigma <= 1.
  $
]
#proof[

  First we prove $I + M$ is invertible.
  It is sufficient to show the symmetric PSD matrix $(I+M)^top (I+M)$ is invertible. This can be done by inspecting its eigenvalues, or equivalently the quadratic forms for unit vectors:
  $
    x^top (I + M)^top (I+M) x
    =& x^top x + x^top (M + M^top) x + x^top M^top M x
    >= 1 + x^top (M+M^top) x.
  $

  Due to the following facts:
  - $x^top A x = x^top (A + A^top) / 2 x + x^top (A - A^top) / 2 x$
  - $x^top (A - A^top) x = (x^top (A - A^top) x)^top = x^top (A^top - A) x = - x^top (A - A^top) x$ and $x^top (A - A^top) x = 0$
  - $x^top A x = x^top (A + A^top) / 2 x$
  we have $x^top (M+M^top)x >=0$ and $x^top (I + M)^top (I+M) x >= 1$ and $det^2(I+M) = det((I+M)^top (I+M)) != 0$, #ie $I+M$ is invertible.

  One can also see that every eigenvalue of $(I+M)^top (I+M)$ or $(I+M) (I+M)^top$ is larger than 1 and the largest absolute eigenvalue of $((I+M)^top (I+M))^(-1)$ is smaller than $1$.
  Therefore, we have
  $
    norm((I+M)^(-1))_sigma
    =&  sup_(norm(x) = 1) sqrt(x^top (I+M)^(-1) (I+M)^(-top) x)
    =&  sup_(norm(x) = 1) sqrt(x^top ((I+M)^top (I+M))^(-1) x)
    <=& 1
  $

]

Unfortunately, such PSD-ness is not closed #wrt matrix product.
Even if we can prove that $-Delta$ is initially PSD and $U V^(-top)$ becomes PSD fast, we cannot ensure that $-Delta^top U V^(-top)$ becomes PSD fast.


Whatever, we can try some limiting and particular cases to see what is going on.

===== Approximated Auto-PSD-ize of $U V^invtop$

Experiments say $U V^invtop$ becomes PSD gradually. We wonder what is going on.

Assume $U V << 1$ so that $Delta_t approx -I$. In this case, $Delta^top approx -I$ can be co-diagonalizable with $U V^invtop$ by
$
  U_t V_t^invtop = P_t Lambda_t P_t^inv, I = P_t I P_t^inv.
$
And the update of the uncentered alignment $U V^invtop$ can be written as
$
  U_(t+1) V_(t+1)^invtop
  =&  (U_t V_t^invtop + eta I)(I + eta U_t V_t^invtop)^(-1)\
  =&  P_t (Lambda_t + eta I) P_t^inv (P_t (I + eta Lambda_t) P_t^inv)^(-1)\
  =&  P_t (Lambda_t + eta I) P_t^inv P_t (I + eta Lambda_t)^(-1) P_t^inv\
  =&  P_t (Lambda_t + eta I) (I + eta Lambda_t)^(-1) P_t^inv\
  =&  P_t (Lambda_t + eta I) / (I + eta Lambda_t) P_t^inv\
$

Be careful that $U V^invtop$ is not symmetric and the eigenvalues of it may contain complex numbers.

Unfortunately, the real part eigenvalue of $U V^invtop$ is not very satisfying because empirically it does not resemble the extreme auto anti-alignment during the sign auto-alignment stage of scalar networks:
- In scalar networks, starting from negatively aligned initialization, the alignment worsens extremely until one of the misaligned signs are flipped. It shows a extreme negativity-positivity fluctuation pattern. See #link("file://automath/scalar_dln.ipynb") for details.
- However, for eigenvalues, the real part of the negative eigenvalues decrease to zero almost smoothly and monotonically

Maybe a more direct candidate: the sign of diagonals of $U V$?
However, in the scalar case, we use anti-alignment to argue the termination of the sign auto-alignment. If we simply use the diagonals of $U V$, then it is hard to connect it to the alignment $U V^invtop$.
Moreover, empirically the negative diagonals also vanishes smoothly and monotonically.
They cannot be responsible for the spikes in $norm(U V^invtop - I)$.
However, if we simulate the dynamics of the eigenvalues by
$
  lambda_(t+1) = (lambda_t + eta dot 1) / (1 + eta dot lambda_t),
$
then we can find that 
- when eigenvalues are fully real, then one can observe the spikes
- when eigenvalues are complex, the vanishing of the real part is smooth and monotonic
- when eigenvalues have small imaginary parts, negative real part increases first and the becomes positive smoothly
#grid(columns: (1fr, 1fr, 1fr, 1fr), inset: 4pt, align: center)[
  #image("pics/change_of_uncentered_alignment_complex_value.png", width: 50%)

  $lambda_t$ starting from $-2 + 10i$ with $eta=10^(-2)$
][
  #image("pics/change_of_uncentered_alignment_real_value.png", width: 50%)

  $lambda_t$ starting from $-2$ with $eta=10^(-1)$
][
  #image("pics/change_of_uncentered_alignment_smaller_complex_value.png", width: 50%)
  $lambda_t$ starting from $-5 + 2i$ with $eta=10^(-2)$
][
  #image("pics/change_of_uncentered_alignment_circle.png", width: 50%)
  $lambda_t$ starting from $-10+1j$ with $eta=2 times 10^(-3)$
]
The tension seems to be transferred to the imaginary part. We need figure out what the imaginary parts mean.
More specifically, what the imaginary part mean to the auto anti-alignment during the sign auto-alignment and how such tension ensures that the real part will finally become positive.
Plotting real and the imaginary parts together show that the eigenvalues form a circle on the complex plane. By computing the bisection of the initial $lambda_i$ and the limiting point $1+0i$, we find the center of the circle is $(abs(lambda_i)^2 - 1) / (2 im(lambda_i)) i$.
Now the only thing that matters is the angle:
$
  lambda_(t+1) - (abs(lambda_i)^2 - 1) / (2 im(lambda_i)) i
  =& 
$


#TODO[
  Try this for the PSD-ness of $Delta^top U V^invtop$:

  Focus on initial stages, where $U V << I$ so that its anti-symmetric-ness is ignorable and the complex part of $Delta$'s eigenvalues are very small, following the perturbation theory for eigenvalues.
  
  Then prove that at initial stages, $U V^invtop$'s eigenvalues rotate fast so that they have large or even equal positive real parts compared to the imaginary parts.
  Perturbation theory is also needed here. 


  As a result, after multiplying $Delta^top$ and $U V^invtop$ together, the negative real parts (produced by $U V$ and $U V^invtop$, which is significantly smaller than the positive parts from $I$ multiplied with $U V^invtop$). As a result, $Delta^top U V^invtop$ now has positive real parts in eigenvalues and it is very close to PSD. However, this is not enough to ensure that $I - eta Delta^top U V^invtop$ is PSD because all positive real parts in eigenvalues do not imply PSD-ness.
]




==== New Non-Scalar Stage: Passive Auto-Symmetrization

By auto-symmetrization, we mean $Delta_t$ is getting closer to symmetric as training goes on.
This requires that
+ the anti-symmetric part decreases very fast, and 
+ the symmetric part decreases very slow, holds still or even increases
  - Counter-intuitively, experiments show that the symmetric part actually increases

We first derive why anti-symmetric part decreases:
$
  Delta_(t+1) - Delta_(t+1)^top
  =&  U_(t+1) V_(t+1) - (U_(t+1)V_(t+1))^top\
  =&  U_(t+1) V_(t+1) - V_(t+1)^top U_(t+1)^top\
  =&  (U_t - eta Delta_t V_t^top)(V_t - eta U_t^top Delta_t) - (V_t - eta U_t^top Delta_t)^top (U_t - eta Delta_t V_t^top)^top\
  =&  U_t V_t - (U_t V_t)^top - eta (Delta_t V_t^top V_t + U_t U_t^top Delta_t - V_t^top V_t Delta_t^top - Delta_t^top U_t U_t^top) + eta^2 (Delta_t V_t^top U_t^top Delta_t - Delta_t^top U_t V_t Delta_t^top)\
  =&  U_t V_t - U_t^top V_t^top - eta ((U_t V_t) V_t^top V_t + U_t U_t^top (U_t V_t) - V_t^top V_t (U_t V_t)^top - (U_t V_t)^top U_t U_t^top) + O(eta^2)\
  =& "anti-sym"(U_t V_t - eta ((U_t V_t) V_t^top V_t + U_t U_t^top (U_t V_t))) + O(eta^2)\
$
Every step will decrease the anti-symmetric part by a PSD factor.
Since $U$ and $V$ are increasing, the decrease rate will be faster and faster.

Now we turn to the symmetric part.

$
  Delta_(t+1) + Delta_(t+1)^top
  =& U_(t+1) V_(t+1) + (U_(t+1)V_(t+1))^top - 2I\
  =&  U_t V_t + (U_t V_t)^top - eta (Delta_t V_t^top V_t + U_t U_t^top Delta_t + V_t^top V_t Delta_t^top + Delta_t^top U_t U_t^top) + eta^2 (Delta_t V_t^top U_t^top Delta_t + Delta_t^top U_t V_t Delta_t^top) - 2I\
  =&  U_t V_t + (U_t V_t)^top - 2I - eta (Delta_t V_t^top V_t + U_t U_t^top Delta_t + V_t^top V_t Delta_t^top + Delta_t^top U_t U_t^top)  + O(eta^2)\
  =&  U_t V_t + (U_t V_t)^top - 2I - eta ((U_t V_t) V_t^top V_t + U_t U_t^top (U_t V_t) + V_t^top V_t (U_t V_t)^top + (U_t V_t)^top U_t U_t^top) \ &+ 2 eta (V_t^top V_t + U_t U_t^top)  + O(eta^2)\
$

It is very confusing: At the end we will have $Delta approx 0$ yet $norm(Delta + Delta^top)_F^2 >> 0$


==== Perturbation Analysis

 

= Ideas

Do interrupting approximate balancedness leads to less alignment?
- Some special initialization method intentionally breaks the balancedness to make fast skip of saddles and accelerate convergence. 

#bibliography("ref.bib")
