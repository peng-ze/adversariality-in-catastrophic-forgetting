import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator


r"""performance of algorithms

        \begin{tabular}{lccccccccc}
            \toprule
            & \multicolumn{3}{c}{10-Split CIFAR100} & \multicolumn{3}{c}{20-Split CIFAR100} & \multicolumn{3}{c}{25-Split TinyImageNet}\\
            \cmidrule(lr){2-4}
            \cmidrule(lr){5-7}
            \cmidrule(lr){8-10}
            & $\acc$ \bypercent & $\bwt$ \bypercent  & $\immAcc$\bypercent 
            & $\acc$ \bypercent & $\bwt$ \bypercent  & $\immAcc$\bypercent 
            & $\acc$ \bypercent & $\bwt$ \bypercent  & $\immAcc$\bypercent \\
            \midrule
            EWC$^\ddagger$ & $70.77$ \hphantom{$\pm 0.00$}  & $-2.83$ \hphantom{$\pm 0.00$}  & $73.32$ \hphantom{$\pm 0.00$}  & $71.66$ \hphantom{$\pm 0.00$}  & $-3.72$ \hphantom{$\pm 0.00$}  & $75.19$ \hphantom{$\pm 0.00$}  & $52.33$ \hphantom{$\pm 0.00$}  & $-6.71$ \hphantom{$\pm 0.00$}  & $58.77$ \hphantom{$\pm 0.00$}  \\
            MAS$^\ddagger$ & $66.93$ \hphantom{$\pm 0.00$}  & $-4.03$ \hphantom{$\pm 0.00$}  & $70.56$ \hphantom{$\pm 0.00$}  & $63.84$ \hphantom{$\pm 0.00$}  & $-6.29$ \hphantom{$\pm 0.00$}  & $69.82$ \hphantom{$\pm 0.00$}  & $47.96$ \hphantom{$\pm 0.00$}  & $-7.04$ \hphantom{$\pm 0.00$}  & $54.72$ \hphantom{$\pm 0.00$}  \\
            SI$^\ddagger$ & $60.57$ \hphantom{$\pm 0.00$}  & $-5.17$ \hphantom{$\pm 0.00$}  & $65.22$ \hphantom{$\pm 0.00$}  & $59.76$ \hphantom{$\pm 0.00$}  & $-8.62$ \hphantom{$\pm 0.00$}  & $67.95$ \hphantom{$\pm 0.00$}  & $45.27$ \hphantom{$\pm 0.00$}  & $-4.45$ \hphantom{$\pm 0.00$}  & $49.54$ \hphantom{$\pm 0.00$}  \\
            LwF$^\ddagger$ & $70.70$ \hphantom{$\pm 0.00$}  & $-6.27$ \hphantom{$\pm 0.00$}  & $76.34$ \hphantom{$\pm 0.00$}  & $74.38$ \hphantom{$\pm 0.00$}  & $-9.11$ \hphantom{$\pm 0.00$}  & $83.03$ \hphantom{$\pm 0.00$}  & $56.57$ \hphantom{$\pm 0.00$}  & $-11.19$ \hphantom{$\pm 0.00$}  & $67.31$ \hphantom{$\pm 0.00$}  \\
            MEGA$^\ddagger$ & $54.17$ \hphantom{$\pm 0.00$}  & $-2.19$ \hphantom{$\pm 0.00$}  & $56.14$ \hphantom{$\pm 0.00$}  & $64.98$ \hphantom{$\pm 0.00$}  & $-5.13$ \hphantom{$\pm 0.00$}  & $69.85$ \hphantom{$\pm 0.00$}  & $57.12$ \hphantom{$\pm 0.00$}  & $-5.90$ \hphantom{$\pm 0.00$}  & $62.78$ \hphantom{$\pm 0.00$}  \\
            A-GEM$^\ddagger$ & $49.57$ \hphantom{$\pm 0.00$}  & $-1.13$ \hphantom{$\pm 0.00$}  & $50.59$ \hphantom{$\pm 0.00$}  & $61.91$ \hphantom{$\pm 0.00$}  & $-6.88$ \hphantom{$\pm 0.00$}  & $68.45$ \hphantom{$\pm 0.00$}  & $53.32$ \hphantom{$\pm 0.00$}  & $-7.68$ \hphantom{$\pm 0.00$}  & $60.69$ \hphantom{$\pm 0.00$}  \\
            \midrule
            GAGP* \citep{gagp}                      &  $74.77$ \nostd                   & $-1.00$ \nostd                & $75.79$ \nostd             &  $80.82$ \nostd                   & $-2.19$ \nostd               & $82.90$ \nostd                     &  \nocomp{$64.17$ \nostd}                & \nocomp{$-0.41$ \nostd}                & \nocomp{$64.56$ \nostd} \\
            AdaBOP* \citep{non_GP_method_results}   &  $76.56$ \nostd                   & $-2.56$ \nostd                & $78.86$ \nostd             &  $79.65$ \nostd                   & $-3.95$ \nostd               & $83.40$ \nostd                     &  $63.01$ \nostd                         & $-6.84$ \nostd                         & $69.58$ \nostd \\ 
            TRGP* \citep{trgp}                      &  $74.46$ \nostd                   & $-0.90$ \nostd                & $75.27$ \nostd             &                                   &                              &                                    &  \nocomp{$61.78$ \nostd}                & \nocomp{$-0.5$  \nostd}                & \nocomp{$62.26$ \nostd} \\
            ROGO* \citep{rogo}                      &  $74.04 \pm 0.35$                 &                               &                            &                                   &                              &                                    &  \nocomp{$63.66 \pm 1.24$}              &                               &                \\
            \multicolumn{2}{l}{DF* \citep{forgetting_and_flatness2}}\\
            % \,\, + GPM*                             &  $74.59 \pm 0.33$                 & $\best{-0.00} \pm 0.00$       & $74.59$ \nostd             &                                   &                              &                                    &  $69.92 \pm 0.90$              & $-0.01 \pm 0.00$              & $69.93$ \nostd \\
            \,\, + TRGP*                            &  $76.15 \pm 0.22$                 & $\best{-0.00} \pm 0.00$       & $76.15$ \nostd             &                                   &                              &                                    &  \nocomp{$70.76 \pm 1.09$}              & \nocomp{$-0.00 \pm 0.00$}              & \nocomp{$70.76$ \nostd} \\
            \,\, + ROGO*                            &  $74.68 \pm 0.34$                 & $-0.01 \pm 0.00$              & $74.69$ \nostd             &                                   &                              &                                    &  \nocomp{$71.07 \pm 1.69$}              & \nocomp{$-0.01 \pm 0.00$}              & \nocomp{$71.08$ \nostd} \\
            \,\, + SGP*                             &  $76.50 \pm 0.61$                 & $\best{-0.00} \pm 0.00$       & $76.50$ \nostd             &                                   &                              &                                    &  \nocomp{$71.22 \pm 1.40$}              & \nocomp{$-0.00 \pm 0.00$}              & \nocomp{$71.22$ \nostd} \\ 
            SD* \citep{sd}\\
            % \,\, + GPM*                                       &  $73.53 \pm 0.44$                 & $-0.83 \pm 0.31$              & $74.28$ \nostd             & $80.71 \pm 0.82$                  & $-0.73 \pm 0.27$             & $81.40$ \nostd                     &  $62.39 \pm 0.56$              & $-0.61 \pm 0.11$              & $62.98$ \nostd \\
            \,\, + NSCL*                                      &  $75.97 \pm 0.66$                 & $-2.88 \pm 0.89$              & $78.56$ \nostd             & $76.50 \pm 1.02$                  & $-3.99 \pm 0.96$             & $80.29$ \nostd                     &  $60.38 \pm 0.75$                       & $-4.81 \pm 1.00$                       & $65.00$ \nostd \\
            \,\, + TRGP*                                      &  $75.50 \pm 0.35$                 & $-0.96 \pm 0.09$              & $76.36$ \nostd             & $83.84 \pm 0.12$                  & $-0.72 \pm 0.20$             & $84.52$ \nostd                     &  $65.80 \pm 0.16$                       & $-0.49 \pm 0.08$                       & $66.27$ \nostd \\
            GPCNS* \citep{gpcns}                    &  $74.40 \pm 0.42$                 & $-2.16 \pm 0.92$              & $76.34$ \nostd             &                                   &                              &                                    &  \nocomp{$63.78 \pm 0.62$}              & \nocomp{$-2.84 \pm 1.15$}              & \nocomp{$66.48$ \nostd} \\
            % \,\, + GPM*                             &  $73.84 \pm 0.29$                 & $-0.26 \pm 0.09$              & $74.07$ \nostd             &                                   &                              &                                    &  $61.26 \pm 0.44$              & $-1.25 \pm 0.36$              & $62.45$ \nostd \\
            \,\, + TRGP*                            &  $75.58 \pm 0.36$                 & $-0.06 \pm 0.33$              & $75.63$ \nostd             &                                   &                              &                                    &  \nocomp{$66.07 \pm 0.47$}              & \nocomp{$+0.03 \pm 0.29$}              & \nocomp{$66.04$ \nostd} \\
            \,\, + SGP*                             &  $76.25 \pm 0.38$                 & $-0.13 \pm 0.05$              & $76.37$ \nostd             &                                   &                              &                                    &  \nocomp{$63.98 \pm 0.53$}              & \nocomp{$-0.81 \pm 0.31$}              & \nocomp{$64.75$ \nostd} \\
            \midrule
            NSCL* \citep{nscl}                      &  $73.77$ \hphantom{$\pm 0.00$}    & $-1.60$ \hphantom{$\pm 0.00$} & $75.21$ \hphantom{$\pm 0.00$} &  $75.95$ \hphantom{$\pm 0.00$}    & $-3.66$ \hphantom{$\pm 0.00$} & $79.43$ \hphantom{$\pm 0.00$}     &  $58.28$ \hphantom{$\pm 0.00$}    & $-6.05$ \hphantom{$\pm 0.00$} & $64.09$ \hphantom{$\pm 0.00$}         \\
            NSCL                                    &   $77.95 \pm 0.62$                & $-9.16 \pm 0.56$              & $86.19 \pm 0.28$              & $76.03 \pm 0.70$                  & $-13.95 \pm 0.68$             & $89.28 \pm 0.78$                  & $52.67 \pm 1.63$                  & $-16.73 \pm 1.10$             & $68.73 \pm 0.72$                      \\
            \,\, $+\spectralReg$                   &   $81.96 \pm 0.79$                & $-8.44 \pm 0.84$              & $\localBest{\best{89.55}} \pm 0.31$       & $82.93 \pm 0.69$                  & $-10.71 \pm 0.87$             & $\localBest{\best{93.10}} \pm 0.25$           & $68.75 \pm 0.72$                  & $-9.10 \pm 1.00$              & $\localBest{77.49} \pm 0.42$          \\
            \,\, $+\spectralReg+\bGP{}$     &   $\localBest{86.61} \pm 0.40$    & $\localBest{-1.43} \pm 0.45$  & $87.89 \pm 0.12$              & $\localBest{90.30} \pm 0.50$      & $\localBest{-0.93} \pm 0.31$  & $91.18 \pm 0.36$                  & $\localBest{73.23} \pm 0.34$      & $\localBest{-0.94} \pm 0.34$  & $74.13 \pm 0.43$                      \\
            \midrule
            GPM* \cite{gpm}               &   \hphantom{$\pm 0.00$}           &  \hphantom{$\pm 0.00$}        &  \hphantom{$\pm 0.00$}        &  $72.48$ \hphantom{$\pm 0.00$}    & $\best{-0.00}$ \hphantom{$\pm 0.00$} & $72.48$ \hphantom{$\pm 0.00$}     &  \nocomp{$60.41$ \hphantom{$\pm 0.00$}}    & \nocomp{$-0.00$ \hphantom{$\pm 0.00$}} & \nocomp{$60.41$ \hphantom{$\pm 0.00$}}         \\
            GPM                                     &   $76.79 \pm 0.65$                & $-9.98 \pm 0.75$              & $86.77 \pm 0.31$              & $69.95 \pm 0.93$                  & $-18.14 \pm 1.18$             & $88.08 \pm 0.52$                  & $59.74 \pm 1.11$                  & $-13.73 \pm 1.06$             & $73.46 \pm 0.38$                      \\
            \,\, $+\spectralReg$                   &   $80.19 \pm 0.89$                & $-8.97 \pm 1.07$              & $\localBest{89.16} \pm 0.39$  & $77.56 \pm 2.45$                  & $-14.89 \pm 2.67$             & $\localBest{92.45} \pm 0.29$      & $63.49 \pm 0.86$                  & $-13.55 \pm 0.83$             & $\localBest{77.04} \pm 0.32$          \\
            \,\, $+\spectralReg+\bGP{}$     &   $\localBest{86.32} \pm 0.30$    & $\localBest{-0.85} \pm 0.24$       & $87.17 \pm 0.16$              & $\localBest{89.75} \pm 0.24$      & $-0.35 \pm 0.13$       & $90.10 \pm 0.28$                  & $\localBest{72.70} \pm 0.23$      & $\best{-0.06} \pm 0.18$       & $72.76 \pm 0.27$                      \\
            \midrule
            SGP* \cite{sgp}               &  $76.05$ \hphantom{$\pm 0.00$} & $\localBest{}{-0.01}$ \hphantom{$\pm 0.00$} & $76.06$ \hphantom{$\pm 0.00$} &   \hphantom{$\pm 0.00$}           &  \hphantom{$\pm 0.00$}        &  \hphantom{$\pm 0.00$}            &  \nocomp{$62.83$ \hphantom{$\pm 0.00$}}    & \nocomp{$-0.01$ \hphantom{$\pm 0.00$}} & \nocomp{$62.84$ \hphantom{$\pm 0.00$}}         \\
            SGP                                     &   $81.28 \pm 0.57$                & $-4.81 \pm 0.34$              & $86.09 \pm 0.29$              & $77.88 \pm 1.24$                  & $-10.50 \pm 1.25$             & $88.39 \pm 0.72$                  & $66.55 \pm 0.59$                  & $-8.16 \pm 0.60$              & $74.71 \pm 0.26$                      \\
            \,\, $+\spectralReg$                   &   $84.43 \pm 0.33$                & $-5.07 \pm 0.43$              & $\localBest{89.50} \pm 0.20$  & $86.64 \pm 0.70$                  & $-5.86 \pm 0.72$              & $\localBest{92.50} \pm 0.37$      & $73.87 \pm 0.56$                  & $-4.47 \pm 0.48$              & $\localBest{\best{78.33}} \pm 0.10$               \\
            \,\, $+\spectralReg+\bGP{}$     &   $\localBest{\best{87.37}} \pm 0.21$         & $-1.06 \pm 0.32$  & $88.43 \pm 0.24$              & $\localBest{\best{91.35}} \pm 0.28$           & $\localBest{-1.22} \pm 0.24$  & $92.57 \pm 0.29$                  & $\localBest{\best{75.72}} \pm 0.42$           & $\localBest{-1.31} \pm 0.30$       & $77.02 \pm 0.39$                      \\
            \bottomrule
        \end{tabular}

        nocomp-marked data is results for MiniImageNet containing 200 classes.

"""

SIMPLIFIED_BASELINES = True # remove convnext baselines and use convnext+Lσ as the baseline

# 简化 ResNet 基线：只保留指定集合中的基线
SIMPLIFIED_RESNET_BASELINES = True
RESNET_BASELINES_TO_KEEP = {'SI', 'EWC', 'LwF', 'GAGP', 'AdaBOP', 'ROGO'}  # 保留的基线名称集合

# ============================================================
# Nature-style settings
# ============================================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.5,
    'axes.labelsize': 8,
    'axes.titlesize': 8,
    'xtick.labelsize': 6.8,
    'ytick.labelsize': 6.8,
    'legend.fontsize': 8,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.major.size': 3,
    'xtick.major.pad': 1.75,
    'ytick.major.size': 4,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'mathtext.default': 'regular',
})

# ============================================================
# Data
# ============================================================
datasets = ['10s', '20s', '25s']
dataset_labels = ['10-Split CIFAR-100', '20-Split CIFAR-100', '25-Split TinyImageNet']

# ACC data - external baselines (value, std) - std=None means no error bar
baselines_acc = {
    'A-GEM': {'10s': (49.57, None), '20s': (61.91, None), '25s': (53.32, None)},
    'MEGA':  {'10s': (54.17, None), '20s': (64.98, None), '25s': (57.12, None)},
    'SI':    {'10s': (60.57, None), '20s': (59.76, None), '25s': (45.27, None)},
    'MAS':   {'10s': (66.93, None), '20s': (63.84, None), '25s': (47.96, None)},
    'LwF':   {'10s': (70.70, None), '20s': (74.38, None), '25s': (56.57, None)},
    'EWC':   {'10s': (70.77, None), '20s': (71.66, None), '25s': (52.33, None)},
    'ROGO':  {'10s': (74.04, 0.35), '20s': None,          '25s': (63.66, 1.24)},
    'TRGP':  {'10s': (74.46, None), '20s': None,          '25s': (61.78, None)},
    'GAGP':  {'10s': (74.77, None), '20s': (80.82, None), '25s': (64.17, None)},
    'AdaBOP':{'10s': (76.56, None), '20s': (79.65, None), '25s': (63.01, None)},
}

# ACC data - NSCL variants (value, std)
nscl_acc = {
    'NSCL*':                              {'10s': (73.77, None), '20s': (75.95, None), '25s': (58.28, None)},
    'NSCL':                               {'10s': (77.95, 0.62), '20s': (76.03, 0.70), '25s': (52.67, 1.63)},
    r'NSCL+$\mathcal{L}_{\sigma}$':       {'10s': (81.96, 0.79), '20s': (82.93, 0.69), '25s': (68.75, 0.72)},
    r'NSCL+$\mathcal{L}_{\sigma}$+b.GP':  {'10s': (86.61, 0.40), '20s': (90.30, 0.50), '25s': (73.23, 0.34)},
}

# ACC data - GPM variants (value, std)
gpm_acc = {
    'GPM*':                               {'10s': None,           '20s': (72.48, None), '25s': (60.41, None)},
    'GPM':                                {'10s': (76.79, 0.65),  '20s': (69.95, 0.93), '25s': (59.74, 1.11)},
    r'GPM+$\mathcal{L}_{\sigma}$':        {'10s': (80.19, 0.89),  '20s': (77.56, 2.45), '25s': (63.49, 0.86)},
    r'GPM+$\mathcal{L}_{\sigma}$+b.GP':   {'10s': (86.32, 0.30),  '20s': (89.75, 0.24), '25s': (72.70, 0.23)},
}

# ACC data - SGP variants (value, std)
sgp_acc = {
    'SGP*':                               {'10s': (76.05, None),  '20s': None,          '25s': (62.83, None)},
    'SGP':                                {'10s': (81.28, 0.57),  '20s': (77.88, 1.24), '25s': (66.55, 0.59)},
    r'SGP+$\mathcal{L}_{\sigma}$':        {'10s': (84.43, 0.33),  '20s': (86.64, 0.70), '25s': (73.87, 0.56)},
    r'SGP+$\mathcal{L}_{\sigma}$+b.GP':   {'10s': (87.37, 0.21),  '20s': (91.35, 0.28), '25s': (75.72, 0.42)},
}

# BWT data - external baselines (value, std)
bwt_baselines = {
    'LwF':   {'10s': (-6.27, None), '20s': (-9.11, None),  '25s': (-11.19, None)},
    'SI':    {'10s': (-5.17, None), '20s': (-8.62, None),  '25s': (-4.45, None)},
    'MAS':   {'10s': (-4.03, None), '20s': (-6.29, None),  '25s': (-7.04, None)},
    'EWC':   {'10s': (-2.83, None), '20s': (-3.72, None),  '25s': (-6.71, None)},
    'AdaBOP':{'10s': (-2.56, None), '20s': (-3.95, None),  '25s': (-6.84, None)},
    'MEGA':  {'10s': (-2.19, None), '20s': (-5.13, None),  '25s': (-5.90, None)},
    'A-GEM': {'10s': (-1.13, None), '20s': (-6.88, None),  '25s': (-7.68, None)},
    'GAGP':  {'10s': (-1.00, None), '20s': (-2.19, None),  '25s': (-0.41, None)},
}

# 过滤 ResNet 基线
if SIMPLIFIED_RESNET_BASELINES:
    baselines_acc = {k: v for k, v in baselines_acc.items() if k in RESNET_BASELINES_TO_KEEP}
    bwt_baselines = {k: v for k, v in bwt_baselines.items() if k in RESNET_BASELINES_TO_KEEP}

# BWT data - NSCL variants (value, std)
nscl_bwt = {
    'NSCL*':                              {'10s': (-1.60, None), '20s': (-3.66, None),  '25s': (-6.05, None)},
    'NSCL':                               {'10s': (-9.16, 0.56), '20s': (-13.95, 0.68), '25s': (-16.73, 1.10)},
    r'NSCL+$\mathcal{L}_{\sigma}$':       {'10s': (-8.44, 0.84), '20s': (-10.71, 0.87), '25s': (-9.10, 1.00)},
    r'NSCL+$\mathcal{L}_{\sigma}$+b.GP':  {'10s': (-1.43, 0.45), '20s': (-0.93, 0.31),  '25s': (-0.94, 0.34)},
}

# BWT data - GPM variants (value, std)
gpm_bwt = {
    'GPM*':                               {'10s': None,           '20s': (0.00, None),   '25s': (0.00, None)},
    'GPM':                                {'10s': (-9.98, 0.75),  '20s': (-18.14, 1.18), '25s': (-13.73, 1.06)},
    r'GPM+$\mathcal{L}_{\sigma}$':        {'10s': (-8.97, 1.07),  '20s': (-14.89, 2.67), '25s': (-13.55, 0.83)},
    r'GPM+$\mathcal{L}_{\sigma}$+b.GP':   {'10s': (-0.85, 0.24),  '20s': (-0.35, 0.13),  '25s': (-0.06, 0.18)},
}

# BWT data - SGP variants (value, std)
sgp_bwt = {
    'SGP*':                               {'10s': (-0.01, None),  '20s': None,           '25s': (-0.01, None)},
    'SGP':                                {'10s': (-4.81, 0.34),  '20s': (-10.50, 1.25), '25s': (-8.16, 0.60)},
    r'SGP+$\mathcal{L}_{\sigma}$':        {'10s': (-5.07, 0.43),  '20s': (-5.86, 0.72),  '25s': (-4.47, 0.48)},
    r'SGP+$\mathcal{L}_{\sigma}$+b.GP':   {'10s': (-1.06, 0.32),  '20s': (-1.22, 0.24),  '25s': (-1.31, 0.30)},
}

# MiniImageNet markers - these report MiniImageNet results for 25s instead of TinyImageNet
MINIIMAGENET_25S = {'GAGP', 'TRGP', 'ROGO', 'GPM*', 'SGP*'}

if SIMPLIFIED_BASELINES:
    for metrics in [nscl_acc, gpm_acc, sgp_acc, nscl_bwt, gpm_bwt, sgp_bwt]:
        for k in list(metrics.keys()):
            if k.endswith("$"):
                assert 'b.GP' not in k
                metrics.pop(k)  # remove ConvNeXt baseline
                break

# Colors - ResNet baseline uses gray, ConvNeXt stages use blue gradient
c_baseline = '#B0BEC5'
if SIMPLIFIED_BASELINES:
    c_stages = [c_baseline, '#42A5F5', '#1565C0']  # gray, then light to dark blue
else:
    c_stages = [c_baseline, '#90CAF9', '#42A5F5', '#1565C0']  # gray, then light to dark blue

# ============================================================
# Configuration
# ============================================================
# GROUP_BY_METHOD:
#   True  = 按算法种类分组 (NSCL全部, GPM全部, SGP全部) - 方便同一算法内部对比
#   False = 按改装阶段分组 (所有*, 所有base, 所有+Lσ, 所有+Lσ+bGP) - 凸显改装整体效果
GROUP_BY_METHOD = True

# SIMPLE_GROUP_LABELS: (仅当 GROUP_BY_METHOD=True 时生效)
#   True  = 每组只在中间标出算法名 (SGP, GPM, NSCL)
#   False = 标出所有改装阶段名称
SIMPLE_GROUP_LABELS = True

# COMPACT_MODE: 紧凑模式
#   True  = 算法组内条状图无间距，组间间距与基线间距相同，压缩高度
#   False = 正常间距
COMPACT_MODE = False
FIGURE_SIZE_POINTS = (439.144375, 334.045625)
VALUE_FONT_SIZE = 6.8
ACC_BAR_HEIGHT = 0.585
BWT_BAR_HEIGHT = 0.54

# ============================================================
# COMBINED FIGURE: 2 rows × 3 columns
# ============================================================
fig = plt.figure(figsize=tuple(length / 72 for length in FIGURE_SIZE_POINTS), dpi=300)

gs = fig.add_gridspec(2, 3, left=0.085, right=0.995, bottom=0.081, top=0.855,
                       hspace=0.38, wspace=0.45,
                       height_ratios=[1, 1])

# Gap size between groups
GROUP_GAP = 0.5

def value_label_space(ax, labels):
    """Reserve a text-width column plus six points for error-bar clearance."""
    renderer = fig.canvas.get_renderer()
    font = FontProperties(size=VALUE_FONT_SIZE)
    width = max(renderer.get_text_width_height_descent(label, font, False)[0]
                for label in labels)
    return (width + 6 * fig.dpi / 72) / ax.get_window_extent().width

# Helper function to extract value and std from data entry
def get_val_std(entry):
    """Extract (value, std) from data entry. Entry is None or (value, std)."""
    if entry is None:
        return None, None
    return entry[0], entry[1]

# Helper function to collect our methods data
def collect_ours_data(nscl_data, gpm_data, sgp_data, ds):
    """
    Collect all our method variants with stage colors.
    Returns (items, stds, colors, group_sizes) based on GROUP_BY_METHOD setting.
    items: list of (name, value)
    stds: list of std values (None if no std)
    """
    methods = [
        ('GPM', gpm_data),
        ('NSCL', nscl_data),
        ('SGP', sgp_data),
    ]

    all_items = []
    all_stds = []
    all_colors = []
    group_sizes = []

    if GROUP_BY_METHOD:
        # 按算法分组: SGP全部, GPM全部, NSCL全部
        for method_name, method_data in methods:
            keys = list(method_data.keys())
            count = 0
            for stage_idx, k in enumerate(keys):
                entry = method_data[k][ds]
                if entry is not None:
                    val, std = get_val_std(entry)
                    all_items.append((k, val))
                    all_stds.append(std)
                    all_colors.append(c_stages[stage_idx])
                    count += 1
            group_sizes.append(count)
    else:
        # 按阶段分组: 所有*, 所有base, 所有+Lσ, 所有+Lσ+bGP
        for stage_idx in range(3 if SIMPLIFIED_BASELINES else 4):
            count = 0
            for method_name, method_data in methods:
                keys = list(method_data.keys())
                if stage_idx < len(keys):
                    k = keys[stage_idx]
                    entry = method_data[k][ds]
                    if entry is not None:
                        val, std = get_val_std(entry)
                        all_items.append((k, val))
                        all_stds.append(std)
                        all_colors.append(c_stages[stage_idx])
                        count += 1
            group_sizes.append(count)

    return all_items, all_stds, all_colors, group_sizes

def compute_y_positions(n_baselines, group_sizes, bar_height=0.585):
    """Compute y positions with gaps between baseline and our groups."""
    y_pos = []
    y = 0

    if COMPACT_MODE:
        # 紧凑模式：组内无间距，组间间距与基线间距相同
        intra_step = bar_height  # 组内步长等于 bar 高度（无间距）
        inter_gap = 1  # 组间间距与基线间距相同
    else:
        intra_step = 1
        inter_gap = GROUP_GAP

    # Baselines
    for _ in range(n_baselines):
        y_pos.append(y)
        y += 1
    # Gap after baselines
    if n_baselines > 0 and sum(group_sizes) > 0:
        y += inter_gap
    # Our groups with gaps between
    for g_idx, g_size in enumerate(group_sizes):
        for _ in range(g_size):
            y_pos.append(y)
            y += intra_step
        if g_idx < len(group_sizes) - 1 and g_size > 0:
            y += inter_gap
    return np.array(y_pos)

def compute_simple_labels(y_pos, n_baselines, group_sizes, bl_names):
    """Compute simplified labels: baseline names + centered group names."""
    method_names = ['GPM', 'NSCL', 'SGP']
    tick_pos = list(y_pos[:n_baselines])  # baseline positions
    tick_labels = list(bl_names)

    idx = n_baselines
    for g_idx, g_size in enumerate(group_sizes):
        if g_size > 0:
            # Center position of this group
            group_y = y_pos[idx:idx + g_size]
            center_y = (group_y[0] + group_y[-1]) / 2
            tick_pos.append(center_y)
            tick_labels.append(method_names[g_idx])
            idx += g_size

    return tick_pos, tick_labels

# ============================================================
# ROW 1: ACC Comparison (horizontal bars)
# ============================================================
for col_idx, (ds, ds_label) in enumerate(zip(datasets, dataset_labels)):
    ax = fig.add_subplot(gs[0, col_idx])

    # Collect external baselines (sorted by value, lower at bottom)
    bl_raw = [(k, v[ds]) for k, v in baselines_acc.items() if v[ds] is not None]
    bl_raw.sort(key=lambda x: x[1][0])  # sort by value
    bl_items = [(k, v[0]) for k, v in bl_raw]
    bl_stds = [v[1] for k, v in bl_raw]
    bl_colors = [c_baseline] * len(bl_items)

    # Collect our method variants
    ours_items, ours_stds, ours_colors, group_sizes = collect_ours_data(nscl_acc, gpm_acc, sgp_acc, ds)

    # Build final list: baselines at bottom, ours at top
    all_items = bl_items + ours_items
    all_stds = bl_stds + ours_stds
    all_colors = bl_colors + ours_colors

    names = [x[0] for x in all_items]
    vals = [x[1] for x in all_items]
    y_pos = compute_y_positions(len(bl_items), group_sizes, bar_height=ACC_BAR_HEIGHT)
    bars = ax.barh(y_pos, vals, height=ACC_BAR_HEIGHT, color=all_colors, edgecolor='white', linewidth=0.3)

    # 为 MiniImageNet 数据添加斜线填充标记
    if ds == '25s':
        for bar, name in zip(bars, names):
            if name in MINIIMAGENET_25S:
                bar.set_hatch('//')
                bar.set_edgecolor('gray')

    # 只对有 std 的数据添加 error bar
    for i, std in enumerate(all_stds):
        if std is not None:
            ax.errorbar(vals[i], y_pos[i], xerr=std, fmt='none',
                       elinewidth=0.8, capsize=2, capthick=0.8, color='black')

    for bar, val, std in zip(bars, vals, all_stds):
        ax.annotate(f'{val:.1f}',
                    xy=(val + (std or 0), bar.get_y() + bar.get_height()/2),
                    xytext=(3, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=VALUE_FONT_SIZE, color='#333333')

    # Set y-axis labels
    if GROUP_BY_METHOD and SIMPLE_GROUP_LABELS:
        bl_names = [x[0] for x in bl_items]
        tick_pos, tick_labels = compute_simple_labels(y_pos, len(bl_items), group_sizes, bl_names)
        ax.set_yticks(tick_pos)
        ax.set_yticklabels(tick_labels, fontsize=6.8)
    else:
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=6.8)

    ax.set_xlabel('ACC (%)', fontsize=7.5, labelpad=0)
    ax.set_title(ds_label, fontsize=8, fontweight='bold', pad=6)

    min_v = min(vals) - 5
    label_space = value_label_space(ax, [f'{val:.1f}' for val in vals])
    max_bar = max(val + (std or 0) for val, std in zip(vals, all_stds))
    max_v = (max_bar - label_space * min_v) / (1 - label_space)
    ax.set_xlim(min_v, max_v)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    ax.tick_params(axis='y', length=0)
    ax.margins(y=0.02)
    ax.grid(axis='x', alpha=0.15, linewidth=0.4)

    ax.text(-0.12, 1.05, chr(97 + col_idx), transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top')

# ============================================================
# ROW 2: BWT Comparison (horizontal bars, closer to 0 is better)
# ============================================================
for col_idx, (ds, ds_label) in enumerate(zip(datasets, dataset_labels)):
    ax = fig.add_subplot(gs[1, col_idx])

    # Collect external baselines (sorted by value, most negative at bottom)
    bl_raw = [(k, v[ds]) for k, v in bwt_baselines.items() if v[ds] is not None]
    bl_raw.sort(key=lambda x: x[1][0])  # sort by value
    bl_items = [(k, v[0]) for k, v in bl_raw]
    bl_stds = [v[1] for k, v in bl_raw]
    bl_colors = [c_baseline] * len(bl_items)

    # Collect our method variants
    ours_items, ours_stds, ours_colors, group_sizes = collect_ours_data(nscl_bwt, gpm_bwt, sgp_bwt, ds)

    # Build final list: baselines at bottom, ours at top
    all_items = bl_items + ours_items
    all_stds = bl_stds + ours_stds
    all_colors = bl_colors + ours_colors

    names = [x[0] for x in all_items]
    vals = [x[1] for x in all_items]
    y_pos = compute_y_positions(len(bl_items), group_sizes, bar_height=BWT_BAR_HEIGHT)
    bars = ax.barh(y_pos, vals, height=BWT_BAR_HEIGHT, color=all_colors, edgecolor='white', linewidth=0.3)

    # 为 MiniImageNet 数据添加斜线填充标记
    if ds == '25s':
        for bar, name in zip(bars, names):
            if name in MINIIMAGENET_25S:
                bar.set_hatch('//')
                bar.set_edgecolor('gray')

    # 只对有 std 的数据添加 error bar
    for i, std in enumerate(all_stds):
        if std is not None:
            ax.errorbar(vals[i], y_pos[i], xerr=std, fmt='none',
                       elinewidth=0.8, capsize=2, capthick=0.8, color='black')

    x_max = 1.5
    label_space = value_label_space(ax, [f'{val:.2f}' for val in vals])
    min_bar = min(val - (std or 0) for val, std in zip(vals, all_stds))
    x_min = (min_bar - label_space * x_max) / (1 - label_space)
    for bar, val in zip(bars, vals):
        ax.text(0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', transform=ax.get_yaxis_transform(),
                ha='left', va='center', fontsize=VALUE_FONT_SIZE, color='#333333')

    # Set y-axis labels
    if GROUP_BY_METHOD and SIMPLE_GROUP_LABELS:
        bl_names = [x[0] for x in bl_items]
        tick_pos, tick_labels = compute_simple_labels(y_pos, len(bl_items), group_sizes, bl_names)
        ax.set_yticks(tick_pos)
        ax.set_yticklabels(tick_labels, fontsize=6.8)
    else:
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=6.8)

    ax.set_xlabel('BWT (%)', fontsize=7.5, labelpad=0)
    ax.set_title(ds_label, fontsize=8, fontweight='bold', pad=6)
    ax.axvline(x=0, color='#666', linewidth=0.5, linestyle='-')
    ax.set_xlim(x_min, x_max)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    ax.tick_params(axis='y', length=0)
    ax.margins(y=0.02)
    ax.grid(axis='x', alpha=0.12, linewidth=0.4)

    ax.text(-0.12, 1.05, chr(100 + col_idx), transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top')

# Legend at top
# ============================================================
from matplotlib.patches import Patch, Rectangle

# Create legend with gap between ResNet and ConvNeXt groups

if SIMPLIFIED_BASELINES:
    legend_labels = ['Baseline (ResNet)', '', r'High-Plasticity Baseline (ConvNeXt+$\mathcal{L}_{\sigma}$)', r'+backGP', '', 'MiniImageNet']
    legend_handles = [
        Patch(facecolor=c_stages[0], edgecolor='white', linewidth=0.5),  # ResNet
        Rectangle((0, 0), 1, 1, fill=False, edgecolor='none', visible=False),  # spacer
        Patch(facecolor=c_stages[1], edgecolor='white', linewidth=0.5),  # ConvNeXt +Lσ
        Patch(facecolor=c_stages[2], edgecolor='white', linewidth=0.5),  # +Lσ+b.GP
        Rectangle((0, 0), 1, 1, fill=False, edgecolor='none', visible=False),  # spacer
        Patch(facecolor=c_baseline, edgecolor='gray', linewidth=0.5, hatch='//////'),  # MiniImageNet
    ]
else:
    legend_labels = ['Baseline (ResNet)', '', 'High-Plasticity Baseline (ConvNeXt)', r'+$\mathcal{L}_{\sigma}$', r'+backGP', '', 'MiniImageNet']
    legend_handles = [
        Patch(facecolor=c_stages[0], edgecolor='white', linewidth=0.5),  # ResNet
        Rectangle((0, 0), 1, 1, fill=False, edgecolor='none', visible=False),  # spacer
        Patch(facecolor=c_stages[1], edgecolor='white', linewidth=0.5),  # ConvNeXt
        Patch(facecolor=c_stages[2], edgecolor='white', linewidth=0.5),  # +Lσ
        Patch(facecolor=c_stages[3], edgecolor='white', linewidth=0.5),  # +Lσ+b.GP
        Rectangle((0, 0), 1, 1, fill=False, edgecolor='none', visible=False),  # spacer
        Patch(facecolor=c_stages, edgecolor='gray', linewidth=0.5, hatch='////'),  # MiniImageNet
    ]
legend_entries = [(handle, label) for handle, label in zip(legend_handles, legend_labels) if label]
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
row_gap = (fig.axes[0].xaxis.label.get_window_extent(renderer).y0
           - fig.axes[3].title.get_window_extent(renderer).y1)
top_title = max(ax.title.get_window_extent(renderer).y1 for ax in fig.axes[:3])
legend_bottom = (top_title + row_gap) / fig.bbox.height
fig.legend([entry[0] for entry in legend_entries], [entry[1] for entry in legend_entries],
           loc='lower center', ncol=len(legend_entries), fontsize=8,
           bbox_to_anchor=(0.5, legend_bottom), borderaxespad=0, borderpad=0,
           frameon=False, handlelength=1.0,
           handletextpad=0.4, columnspacing=0.9)

# Save
# ============================================================
output_dir = Path(__file__).resolve().parent / 'outputs' / 'main3' / 'performance'
output_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(output_dir / 'figure_combined.pdf', dpi=300)
plt.savefig(output_dir / 'figure_combined.png', dpi=300)
plt.close()

print("Combined figure saved!")

