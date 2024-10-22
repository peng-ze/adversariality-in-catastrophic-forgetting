#import "templates/beamer-defs.typ": *
#import "templates/defs.typ": *
#import "templates/boxes.typ": *
#import "@preview/slydst:0.1.1": *

#set text(font: default_fonts, size: 12pt)

#show: slides.with(
  title: "灾难性遗忘背后的对抗性", // Required
  date: datetime.today().display(),
  authors: "彭泽",
  layout: "medium",
  ratio: 16/9,
)

#let gen(prior: $distribution(S)$, posterior: $distribution(W mid S)$) = $"GE"(#prior, #posterior)$


#let old(content) = $#content _"旧"$
#let new(content) = $#content _"新"$
#let Purple(content)=text(fill: purple)[#content]
#let Blue(content)=text(fill: blue)[#content]
#let Green(content)=text(fill: olive)[#content]
#let param = $vec(theta)$
#let oldparam = $old(param)$
#let newparam = $new(param)$
#let task = $T$
#let oldtask = $old(task)$
#let newtask = $new(task)$
#let loss = $hat(cal(L))$
#let oldloss = $old(loss)$
#let newloss = $new(loss)$
#let forget = $Delta loss$
#let update = $Delta param$
#let oldHessian = $H_(oldparam)$

== 目录

#outline()

= 背景

== 持续学习

#align(horizon)[

设 $oldtask, newtask$ 为两个任务的训练集，持续学习可建模为以下过程：

$
    param_0 -->^(oldtask) oldparam -->^(newtask) newparam
$
遗忘：旧任务（训练）损失的变化 $loss(newparam, oldtask) - loss(oldparam, oldtask)$
]

== 研究现状

=== 算法

#grid(columns: (1fr, 1fr, 1fr), align: center, inset: 3pt)[
  #set text(size: 10pt)
  #blue-box(title: "基于正则化", align: center)[阻止修改旧任务重要的参数][EWC, Online-EWC, IS...]
][
  #set text(size: 10pt)
  #blue-box(title: "基于重放", align: center)[存储并重放旧样本][元学习，蒸馏...]
][
  #set text(size: 10pt)
  #blue-box(title: "参数隔离或扩张", align: center)[为每个任务划定或新增参数][PackNet...]
]

=== 遗忘的成因与性质


#text[
#set text(size: 10pt)
#grid(columns: (1fr, 0.0fr,2.1fr,0.6fr), align: center, inset: 3pt)[#text(fill: olive)[浅网络]][][#text(fill: blue)[深度网络]][]
#grid(columns: (1fr, 1fr, 1.6fr), align: center, inset: 3pt)[
  #green-box(title: "线性回归设定", align: center)[遗忘的解析解，较充分][@lin_theory_2023@doan_theoretical_2021@goldfarb_joint_2024@evron_how_2022@zhao_statistical_2024@li_fixed_2024]
][
  #blue-box(title: "实验", align: center)[平坦性与遗忘@mirzadeh_understanding_2020][网络结构与遗忘@mirzadeh_architecture_2022@mirzadeh_wide_2022]
][
  #blue-box(title: "Hessian 与遗忘", align: center, frame: (thickness: 3pt))[
    旧任务 Hessian 大曲率方向与遗忘
  ][@mirzadeh_architecture_2022@yin_optimization_2021@wu_meta_2023@kong_overcoming_2023]
]
]



== 二阶近似与正则化持续学习方法的本质

#text(size: 10pt)[用#Green[二阶近似]和#Green[*旧*任务 Hessian] 研究遗忘（旧任务损失的变化）：
  $
    forget 
    :=    loss(newparam, oldtask) - loss(oldparam, oldtask) 
    approx& underbrace(update^top nabla oldloss, #text[旧任务被充分优化，$nabla oldloss approx 0$]) + 1/2 update^top oldHessian(oldloss) update \
    approx& 1/2 update^top oldHessian update = 1/2 sum_i Red(lambda_i) dot inner(update, v_i)^2.
  $
更新越靠近大曲率方向（$lambda_i$ 较大的 $v_i$） $==>$ 遗忘越严重
]


=== @yin_optimization_2021@wu_meta_2023: 正则化持续学习方法本质是躲避 $oldHessian$ #Red[大曲率]方向

#text(size: 8pt)[
  #grid(columns: (0.25fr, 1fr, 1fr, 1fr), inset: 2pt, align: horizon + center)[算法][
    #orange-box(align: center)[
      EWC
    ]
  ][
    #orange-box(align: center)[
      Online-EWC
    ]
  ][
    #orange-box(align: center)[元学习]
  ]

  #grid(columns: (0.25fr, 1fr, 1fr, 1fr), align: horizon + center)[估计方法][
    #blue-box(align: center)[
      对角 Fisher 矩阵
    ]
  ][
    #blue-box(align: center)[
      Fisher 矩阵
    ]
  ][
    #blue-box(align: center)[Power Iteration]
  ]
  #green-box(align: center)[
    近似、估计并躲避 $oldHessian$ 大曲率方向
  ]
]

== 文献分析总结

#align(horizon)[
  
  #red-box(align: center)[新任务更新主动靠近 $oldHessian$ 大曲率方向]
  #green-box(align: center)[
    避免新任务更新对齐大曲率方向可缓解遗忘
  ]
  #red-box(align: center)[
    #set text(size: 12pt)
    正则化方法尚未完全消除跨任务对齐现象
  ]
]



= 问题

== 问题版本 1

#grid(columns: (2fr, 1fr), align: left, inset: 3pt)[
  #question("跨任务对齐")[
    #align(center)[
      为什么即使新任务和旧任务使用不同的数据，

      新任务更新仍主动靠近旧任务的大曲率方向？
    ]
  ]

  只是大曲率方向较常见？#text(size: 20pt, fill: white)[✗]
]//[
  //#image("pic/sparsity/log_density.png", height: 45%)
  //#image("pic/sparsity/cdf.png", height: 45%)
//]

== 问题精化：来自 DG 的知识

#grid(columns: (2fr, 1fr), align: left, inset: 3pt)[
  #question("跨任务对齐")[
    #align(center)[
      为什么即使新任务和旧任务使用不同的数据，

      新任务更新仍主动靠近旧任务的大曲率方向？
    ]
  ]
  #grid(columns: (1.4fr, 1fr))[
    只是大曲率方向较常见？#text(size: 20pt, fill: red)[✗]
    #red-box[
      大曲率方向极少 @sagun_empirical_2018@papyan_full_2019@zhang_why_2024
    ][
      方向随机的向量极难对齐
    ]
  ][
    #set align(right)
    #image("pic/sparsity/contribution.png", height: 42%)
  ]
][
  #image("pic/sparsity/log_density.png", height: 45%)
  #image("pic/sparsity/cdf.png", height: 45%)
]

== 问题版本 2


#question("跨任务对齐")[
  #set text(size: 16pt)
  #align(center)[
    为什么即使新任务和旧任务使用不同的数据，

    大曲率方向极端稀少，

    新任务更新仍主动靠近旧任务的大曲率方向？
  ]
]

= 近两周内容：问题验证

== 问题验证

#align(center + horizon)[
#grid(columns: (0.75fr, 0.85fr, 1fr), inset: 3pt)[
  #red-box(title: "必要性", align: center)[
    问题来自文献综述
  ][
    #strike(stroke: (paint: red, thickness: 1.5pt))[直接证据]
  ][
    #strike(stroke: (paint: red, thickness: 1.5pt))[定量结果]
  ]
][
  #green-box(title: "验证内容", align: center)[
    二阶近似的可靠性
  ][
    大曲率方向的稀疏性
  ][
    跨任务对齐
  ]
][
  #blue-box(title: "理论分析铺垫", align: center)[
    确定数据、架构、参数的影响
  ][
    确定理论研究对象
  ][
    符合实际的假设和条件
  ]
]
]

== 基础假设：二阶近似的可靠性

#text(size: 8pt)[
数据集：CIFAR100；$oldtask=#text[随机10个类], newtask=#text[随机10个类]$。
在旧任务上充分训练，然后在新任务的第一个 Epoch 时计算旧任务的损失和二阶近似。
旧任务最后的训练损失未画在图中，但都 $<< 1$。

实线：新任务训练中，旧任务损失实际变化；虚线：二阶近似。
]

#let models = ("ResNet18", "Mixer", "ViT", "ViT-SGD")
#let units = for model in models {
			model
			for i in range(1, 4) {
      [#image("pic/approx/" + model + "/" + str(i) + ".png",)]
		}
} 

#align(horizon)[
#grid(columns: (0.5fr, 1fr, 1fr, 1fr),align: center + horizon,
		..units.at("children")
)
]

#text(size: 10pt)[
  #grid(columns: (0.3fr, 1.2fr, 1fr), inset: 3pt)[#red-box(align: center)[SGD]][
    #blue-box(align: center)[二阶近似可以较好地捕捉新任务初期的遗忘]
  ][
    #blue-box(align: center)[大量遗忘发生在新任务初期(第一步)]
  ]
  #green-box(align: center)[
    借助二阶近似，可以研究新任务初期的大量二阶近似
  ]
]




== 大曲率方向的稀疏性

测量 $oldHessian$ 的特征值分布：

#figure[
	#grid(columns: (0.15fr, 1.2fr), align: left+horizon,
		[ResNet], [#image("pic/sparsity/resnet18.png", height: 40%)]
	)
  #grid(columns: (0.3fr, 0.8fr, 0.3fr, 1fr), align: left + horizon,
    [ViT], [#image("pic/sparsity/vit.png", height: 40%)],
		[Mixer], [#image("pic/sparsity/mixer.png", height: 40%)]
  )
]

== 跨任务对齐：间接证据

#grid(columns: (1fr, 0.3fr, 1fr, 0.3fr, 1.2fr), align: center+horizon)[
  #red-box(align: center)[
    方向随机的更新的\
    理论遗忘值
  ]
][v.s.][
  #blue-box(align: center)[
    真实遗忘
  ]
][$==>$][
  #green-box(align: center)[
    真实更新的方向有偏置
  ]
]
实线：真实遗忘；点状虚线：二阶近似遗忘；长虚线：随机遗忘理论值

#let units = for model in models {
			model
			for i in range(1, 4) {
      [#image("pic/random_forgetting/" + model + "/" + str(i) + ".png", height: 25%)]
		}
} 

#align(horizon)[
#grid(columns: (0.5fr, 1fr, 1fr, 1fr),align: center + horizon,
		..units.at("children")
)
]

#text(size: 10pt)[
#grid(columns: (1.4fr, 1fr), inset: 3pt)[
  #red-box(align: center)[若新任务更新方向是随机的，则几乎不发生遗忘]
][
  #blue-box(align: center)[
    真实和二阶近似情况下的遗忘较大
  ]
]
#green-box(align: center)[
  真实新任务更新存在偏置/对抗性地，蓄意增大遗忘
][
  画饼：若消除了跨任务遗忘，或许真的可以避免灾难性遗忘
]
]


== 跨任务对齐：直接测量投影分布

#text(size: 10pt)[
二阶近似：$forget approx 1/2 update^top oldHessian update = sum_i lambda_i dot inner(v_i, update)^2$。
直接测量 $inner(v_i, update)^2$ 的分布
]

#text(size: 10pt)[
  #figure[
	  #grid(columns: (0.15fr, 1.2fr, 0.4fr), align: left+horizon,
		  [ResNet], [#image("pic/real_proj/resnet.png", height: 39%)],
      [
        #green-box(align: center)[
          新任务更新偏向大曲率方向
        ]
        #red-box(align: center)[
          偏置强度不如预期
        ]
      ]
	  )
    #grid(columns: (0.05fr, 0.35fr, 0.1fr, 1fr), align: left + horizon,
      [ViT], [#image("pic/real_proj/vit.png", height: 40%)],
		  [Mixer], [#image("pic/real_proj/mixer.png", height: 40%)]
    )
  ]
]



== 跨任务对齐：直接测量贡献分布

#text(size: 10pt)[
分解各方向对遗忘的贡献：$
	forget approx 1/2 update^top oldHessian update = 1/2 sum_i underbrace(lambda_i, "重要性") dot underbrace(inner(update, v_i)^2, "大小")$
  $==>$
  测量贡献 $lambda_i dot inner(update, v_i)^2$ 的分布
]

#text(size: 10pt)[
  #figure[
	  #grid(columns: (0.15fr, 1.2fr), align: left+horizon,
		  [ResNet], [#image("pic/real_contribution/resnet.png", height: 28%)]
	  )
    #grid(columns: (0.1fr, 0.5fr, 0.1fr, 1fr), align: left + horizon,
      [ViT], [#image("pic/real_contribution/vit.png", height: 28%)],
		  [Mixer], [#image("pic/real_contribution/mixer.png", height: 25%)]
    )
  ]
]

#green-box(align: center)[
  #set text(size: 10pt)
  少数（十几个）大曲率方向贡献了 $>= 60%$ 的二阶近似遗忘
]


== 跨任务对齐：数据的作用
#text(size: 10pt)[
#grid(columns: (1.3fr, 0.2fr, 1fr), align: horizon + center)[
  #red-box(align: center)[自然图像数据间的相似性 $-->$ 跨任务对齐？]
][$==>$][
  #blue-box(align: center)[
    跨模态持续学习实验
  ]
]

$oldtask=#text[[CV]CIFAR100 随机 10 个类],quad newtask=#text[[NLP] SST-2 情感分类]$
]

#grid(columns: (0.2fr, 1fr), inset: 3pt, align: left + horizon,
  [ViT-SGD], [#image("pic/cvnlp/vit.png", height: 25%)],
  [Mixer], [#image("pic/cvnlp/mixer.png", height: 25%)]
)

#text(size: 10pt)[
#grid(columns: (1fr, 1fr), inset: 3pt)[
  #green-box(align: center)[即便模态不同，遗忘仍集中在大曲率方向]
][
  #red-box(align: center)[集中度不如之前明显]
]
]

== 实验总结

#align(center + horizon)[
  #grid(columns: (1.2fr, 1fr), inset: 3pt, align: center + horizon)[
    #green-box(align: center)[
      二阶近似可用于研究新任务早期遗忘
    ][
      $oldHessian$ 大曲率方向和新任务更新跨任务对齐
    ][
      数据*不是*跨任务对齐的主因
    ]
  ][
    #red-box(align: center)[
      假设 SGD(+momentum)
    ][
      数据集也影响跨任务对齐的强度
    ]
  ]
]

= 后续计划

== 理论分析（预期）
#text(size: 10pt)[
#grid(columns: (0.85fr, 0.1fr, 1fr, 0.1fr, 0.8fr), align: center + horizon, inset: 2pt)[
#blue-box(align: center)[数据不是跨任务对齐的主因]
][$arrow.r.double$][#blue-box[
$
    cancel(param_0, stroke: #(paint: red, thickness: 1pt), angle: #135deg) -->^cancel(oldtask, stroke: #(paint: red, thickness: 1pt)) oldparam -->^cancel(newtask, stroke: #(paint: red, thickness: 1pt)) cancel(newparam, stroke: #(paint: red, thickness: 1pt), angle: #135deg)
$
]][$arrow.r.double$][#blue-box(align: center)[
  $oldHessian$ 被 $oldparam$ 继承到新任务
]]
]

#text(size: 10pt)[
以深度线性网络 (DLN) 为模型：$hat(vec(y)) = W_L dots W_1 vec(x)$
#green-box(title: "旧任务 Hessian")[
  $
    oldHessian approx& F_(oldparam) := ex(p: old(vec(x)) ~ oldtask\, y' ~ softmax(hat(vec(y))), nabla_param ell(oldparam, old(vec(x)), y') times nabla_param ell(oldparam, vec(x), y')^top)\
    =&  [(Blue(W_(i+1) dots W_L) nabla_vec(z) ell nabla_vec(z) ell^top Blue(W_L dots W_(j+1))) kronecker (Blue(W_(i-1) dots W_1) old(vec(x))old(vec(x))^top Blue(W_1^top dots W_(j-1)^top))]_(i, j)
  $
]
#green-box(title: "新任务初始梯度")[
  $
    nabla_param newloss(oldparam)
    =&  [(Blue(W_(i+1) dots W_L) nabla_vec(z) ell) kronecker (Blue(W_(i-1) dots W_1) new(vec(x)))]_(i)
  $
]
]

$oldparam = (W_L, dots, W_1)$ 同时出现在 $oldHessian$ 和新任务更新中；$W_i$ 低秩 @yunis_approaching_2024 

== 理论分析（预期）
#align(center + horizon)[
  #image("pic/answer.png")
]

== 现有方法的不足（预期）

#align(horizon)[
=== 敌在线性层
公共部分实际是 Jacobian，而线性层的 Jacobian 是#Red[数据无关]的

#green-box[
  $
    oldHessian approx& [(Purple(J_(i+1) dots J_L) nabla_vec(z) ell nabla_vec(z) ell^top Purple(J_L dots J_(j+1))) kronecker (Purple(J_(i-1) dots J_1) old(vec(x))old(vec(x))^top Purple(J^1^top dots J_(j-1)^top))]_(i, j)\ 
    =^"线性层"_(J_i = W_i)&  [(Blue(W_(i+1) dots W_L) nabla_vec(z) ell nabla_vec(z) ell^top Blue(W_L dots W_(j+1))) kronecker (Blue(W_(i-1) dots W_1) old(vec(x))old(vec(x))^top Blue(W_1^top dots W_(j-1)^top))]_(i, j)
  $
][
  $
    nabla_param newloss(oldparam)
    =&  [(Purple(J_(i+1) dots J_L) nabla_vec(z) ell) kronecker (Purple(J_(i-1) dots J_1) new(vec(x)))]_(i)\
    =^"线性层"_(J_i = W_i)&  [(Blue(W_(i+1) dots W_L) nabla_vec(z) ell) kronecker (Blue(W_(i-1) dots W_1) new(vec(x)))]_(i)
  $
]
]

== 方法（预期）

#align(center + horizon)[
  #image("pic/method.png")
]

== 参考文献

#text(size:8pt)[
    #bibliography("ref.bib")
]
