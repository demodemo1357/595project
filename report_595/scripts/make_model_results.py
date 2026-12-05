"""Regenerate the current binary BCE report results."""
from make_binary_results import main
from make_inference_results import FIGURE_DATA, BENCHMARK, main as inference_main

if __name__ == "__main__":
    main()
    if BENCHMARK.exists() or FIGURE_DATA.exists():
        inference_main()
