# Dataset folder

Place your X-ray images here, one folder per class. Both layouts work:

**Flat layout** (auto-split 70/15/15):

```
dataset/
  Normal/        *.jpg / *.png
  Osteopenia/    *.jpg / *.png
  Osteoporosis/  *.jpg / *.png
```

**Pre-split layout:**

```
dataset/
  train/Normal/... train/Osteopenia/... train/Osteoporosis/...
  val/...   (optional — carved from train if missing)
  test/...  (optional)
```

Class names are read from the folder names, so a 2-class setup
(Normal / Osteoporosis) works the same way — just omit the Osteopenia folder.
