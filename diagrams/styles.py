from dataclasses import dataclass

@dataclass
class Style:
    color: str
    thickness: float=1.0
    linestyle: str = None
    alpha: float=1.0

    def line(self):
        return {
            'color': self.color,
            'linestyle': self.linestyle if self.linestyle is not None else '-',
            'alpha': self.alpha,
        }

    def shadow(self):
        return {

        }


red =  '#ae3134'
orange = '#e38545'
blue = '#3171ab'
green = '#4ba055'
brown = '#84584d'

import matplotlib.pyplot as plt

def xlength_to_pt(ax, xlen):
    """Convert a length in data coordinates along x-axis to points."""
    if ax is None or ax is plt:
        ax = plt.gca()
    fig = ax.figure
    x0, x1 = ax.get_xlim()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    width_inch = bbox.width
    width_pt = width_inch * 72
    return xlen / (x1 - x0) * width_pt

def ylength_to_pt(ax, ylen):
    """Convert a length in data coordinates along y-axis to points."""
    if ax is None or ax is plt:
        ax = plt.gca()
    fig = ax.figure
    y0, y1 = ax.get_ylim()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    height_inch = bbox.height
    height_pt = height_inch * 72
    return ylen / (y1 - y0) * height_pt

def pt_to_xlength(ax, pt):
    """Convert a length in points to data coordinates along x-axis."""
    if ax is None or ax is plt:
        ax = plt.gca()
    fig = ax.figure
    x0, x1 = ax.get_xlim()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    width_inch = bbox.width
    width_pt = width_inch * 72
    return pt / width_pt * (x1 - x0)

def pt_to_ylength(ax, pt):
    """Convert a length in points to data coordinates along y-axis."""
    if ax is None or ax is plt:
        ax = plt.gca()
    fig = ax.figure
    y0, y1 = ax.get_ylim()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    height_inch = bbox.height
    height_pt = height_inch * 72
    return pt / height_pt * (y1 - y0)

def block_depth_to_layer_depth(depth: int):
    if depth == -1:
        return 1
    if depth < 0:
        raise NotImplementedError(depth)
    return depth * 2 + 2