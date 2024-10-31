#import "local.typ": *
#set page(width: 21cm, height: 40cm, margin: 1.5cm)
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
    #let va = $vec(a)$
    #let vb =$vec(b)$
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

Now we need explicit forms of $gradc_2$. Here comes @assumption:task2_is_regression. According to it, we have
$
  ex(norm([W_(L:i:1)]_i correlation_2)^2)
  =&  sum_i ex(((C_2 repr_2 - onehot)^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top (C_2 repr_2 - onehot)) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =&  
        sum_i ex((onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top onehot) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &-  2 sum_i ex((onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 repr_2) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &+  sum_i ex(((C_2 repr_2)^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 repr_2) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =&  
        sum_i ex((onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top onehot) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &-  2 sum_i ex(onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_2) \
    &+  sum_i ex(input_2^top W_(L:1)^top C_2^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_2)\
$
Since $ex(onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_2)$ is a third-order moment of a Gaussian vector, by @lemma:third_moment, we have $ex(onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_2) = 0$ and by @lemma:second_moment,@lemma:forth_moment and @assumption:task2, we further have
$
  ex(norm([W_(L:i:1)]_i correlation_2)^2)
  =&  
        sum_i ex(p: input_2, ex(p: y_2, onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top onehot) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &+  sum_i ex(p: input_2, input_2^top W_(L:1)^top C_2^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_2)\
  =&  
        sum_i ex(p: input_2, 1/sys trace(C_2 W_(L:i+1) W_(L:i+1)^top C_2^top) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &+  sum_i ex(p: input_2, input_2^top W_(L:1)^top C_2^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_2)\
  #hint[@lemma:forth_moment]
  =&  
        1/sys sum_i norm(C_2 W_(L:i+1))^2 norm(W_(i-1:1))^2 \
    &+  sum_i (trace(W_(L:1)^top C_2^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1)) trace(W_(i-1:1)^top W_(i-1:1)) \
      &quad quad quad quad+ 2 trace(W_(L:1)^top C_2^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1)))\
$

As a result, we have
$
  ex(norm([W_(L:i:1)]_i correlation_2)^2)
  =&  
        1/sys sum_i norm(C_2 W_(L:i+1))^2 norm(W_(i-1:1))^2 
    &+  sum_i (norm(W_(L:i+1)^top C_2^top C_2 W_(L:1))^2 norm(W_(i-1:1))^2 + 2 norm(W_(i-1:1) W_(L:1)^top C_2^top C_2  W_(L:i+1))^2)\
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
#text(size: 8pt)[
$
  &ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)
  = ex((sum_i (gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2))^2)\
  =&  sum_(i, j) ex(gradc_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2 dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2))\
  =&  sum_(i, j) ex((C_2 W_(L:1) input_2 - onehot)^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top (C_2 W_(L:1) input_2 - onehot) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2))\
  =&
        sum_(i, j) ex((onehot^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top onehot) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) input_2))\
    &+  sum_(i, j) ex(input_2^top W_(L:1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) input_2)\
  =&
        sum_(i, j) ex(1/sys dot trace(C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) input_2))\
    &+  sum_(i, j) ex(input_2^top W_(L:1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) input_2)\
  =&
        1/sys sum_(i, j) trace(gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 ) dot trace(input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)\
    &+  sum_(i, j) ex(input_2^top W_(L:1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1) input_2)\
  =&
        1/sys sum_(i, j) trace(gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 ) dot trace(input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)\
    &+  sum_(i, j) (
          trace(W_(L:1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1)) dot trace(W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1))\
          &quad quad quad quad + trace( W_(L:1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1))\
          &quad quad quad quad + trace( W_(L:1)^top C_2^top C_2  W_(L:i+1)  W_(L:i+1)^top gradz_1 gradz_1^top  W_(L:j+1)  W_(L:j+1)^top C_2^top C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1))
        )\
  =&
        1/sys sum_(i, j) trace(gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 ) dot trace(input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)\
    &+  sum_(i, j) (
          trace(gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) W_(L:1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 ) dot trace(input_1^top W_(j-1:1)^top W_(j-1:1) W_(i-1:1)^top W_(i-1:1) input_1)\
          &quad quad quad quad + trace( W_(L:1)^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1))\
          &quad quad quad quad + trace( W_(L:1)^top C_2^top C_2  W_(L:i+1)  W_(L:i+1)^top gradz_1 gradz_1^top  W_(L:j+1)  W_(L:j+1)^top C_2^top C_2 W_(L:1) W_(i-1:1)^top W_(i-1:1) input_1 input_1^top W_(j-1:1)^top W_(j-1:1))
        )\
$
]


= Alignment in $task_1$

We first focus on the alignment between $correlation_1$ and the top eigenvectors of $[W_(L:i:1)]_i$.
This step is important because when involving $task_2$, $[W_(L:i:1)]_i$ will be multiplied again. If $correlation_1$ aligns well when multiplying it for the first time, so will $[W_(L:i:1)]_i correlation_1$ and $[W_(L:i:1)]_i$.

Computing the alignment metric:

#include "lemmas.typ"