export http_proxy=http://172.27.146.92:7890
export https_proxy="$http_proxy" HTTP_PROXY="$http_proxy" HTTPS_PROXY="$http_proxy" all_proxy="$http_proxy" ALL_PROXY="$http_proxy"

jupyter execute download_alignments.ipynb
python all_forgettings.py
python all_alignments.py
python appendix_alignments.py
python scalar_alignment_plots.py
jupyter execute phase_transition.ipynb
