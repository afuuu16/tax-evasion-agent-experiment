"""B2 gradient boosting on audit labels, with class weights. Usage: uv run python -m src.ml.b2 [--seed S ...]"""

from src.ml.latih import main

if __name__ == "__main__":
    main("b2")
