#import "local.typ": *
#set page(width: 30cm, height: 42cm, margin: 1.5cm)
#set heading(numbering: "1.")
#let default_fonts=("Source Han Serif SC", "Source Han Sans SC", )
#show math.equation: set block(breakable: true)

#align(center)[
  #set text(size: 18pt)
  天堂有路你不走，地狱无门你自投
]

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

  If the direction to reduce $F$ is fully contained in the above subspace, then any modification perpendicular to the subspace will also be perpendicular to the $F$-reducing direction. Otherwise, the residual of $F$ from the subspace is a good direction of modification (although infinitesimal).

  To test where $F$ is fully contained in the subspace, we can check whether the projection of $F$ on to the subspace can fully recover the norm of $F$. That is, check whether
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

An immediate implication is $norm(W_(L:i+1))^2 + norm(W_(i-1:1))^2$ remains unchanged across all layers $i$.
This allows us to merge the two summations in the dominator of $agnosticPart$.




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



#bibliography("ref.bib")