# Lantern Grid
An original solver for make.fun's nonogram programming contest.

The solver applies exact line constraints and deterministic search. It uses weighted row and column probabilities to prioritize guesses; those probabilities never override a hard clue. It needs Node 22 and no package installation or network connection.

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output node main.ts
```

Each input subdirectory contains a `puzzle.txt`. The output subdirectory with the same name receives a `solution.txt` using `#` for filled cells and `.` for empty cells. Search is bounded; an unsolved puzzle does not earn points.
