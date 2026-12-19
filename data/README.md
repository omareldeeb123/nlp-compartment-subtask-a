# Data

`en-nn-train.tsv` is the English noun-compound training file of SemEval-2027 Task 5 (ComPartMENT),
Subtask A: 3,480 sentences, 444 compounds. It is included so that every command in the main README
runs without a download.

Columns: `ContextID, Compound, Mod, Head, ModAvg, ModStd, HeadAvg, HeadStd, Context`.

## Source and terms

The file was released by the task organizers (Filip Miletić, Chris Jenkins, Sabine Schulte im Walde)
on Codabench: https://www.codabench.org/competitions/17971/ (tab "Files", archive `train.zip`,
file `train/en-nn-train.tsv`). It is copied here unchanged.

From the terms of the competition:

- The dataset is intended for non-commercial research within the scope of the shared task.
- The annotations (the ratings) are released under CC BY-SA 4.0.
- The sentences come from previously published corpora (ENCOW for present-day English, COHA for
  historical English). They are included by the organizers for convenience and are not relicensed.

We include the file only for this course project and its reproduction. If you use the data for
anything else, get it from Codabench and follow the terms there.
