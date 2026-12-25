# Text for the Project Details form

**Project title**

Finding Navapur's hidden river, riders and rush hours

**GitHub repository URL**

https://github.com/Sourja99/navapur-delivery-time

**Google Colab notebook URL**

https://colab.research.google.com/github/Sourja99/navapur-delivery-time/blob/main/navapur.ipynb

**Documentation URL (optional)**

https://github.com/Sourja99/navapur-delivery-time#readme

**Full Git commit hash (optional)** and **Presentation URL (optional)** can stay empty.

**Methodology, discoveries and reproduction steps**

```
METHOD

We predict delivery time the way a delivery happens: kitchen minutes, plus route distance times minutes per km, plus small additions. Every kitchen, rider, day and hour gets its own learned multiplier. A LightGBM model then corrects what is left, mainly using the rider's day: where they were before, how long they were idle and how soon the next order came. The final prediction averages two versions of our rider list. Local 5-fold RMSE is 4.77 minutes, against about 17.9 for the starter notebook. On 15,573 training orders hidden from every step, it is 4.79.

DISCOVERIES

1. A hidden north-south river with three bridges. Trips of 2 to 4 km take 37 minutes on one side of it and 53 minutes when they cross.
2. Partner C records time in UTC, 5 hours 30 minutes behind the others.
3. Kitchens slow down by about 30% from exactly 12:00 to 14:30 and 19:00 to 22:00, while traffic changes smoothly.
4. Rider ratings follow a nine-week wave, which lets us tell apart riders whose names are missing.
5. At least eight riders seem to mark many orders delivered early. We found nothing that predicts when, so part of that error looks impossible to remove.
6. Each rider is about 17% faster in a five-hour window of their shift.
7. After a long break, the first order runs about 3 minutes late, most of all at quick kitchens, as if the food waits for the rider.
8. Three restaurant clusters add about 6 minutes between 18:00 and 22:00.

REPRODUCTION STEPS

1. Open the notebook in Colab and upload train.csv and test.csv. Or clone the repository and put both files in data/.
2. Choose Run all. Or run pip install -r requirements.txt, then python run.py.
3. The result is submission.csv. Seeds are fixed and no GPU is needed. It takes about 6 minutes on 4 CPU cores, and longer on free Colab.

ACKNOWLEDGEMENT

We used an AI coding assistant to write and test code. No outside data and no hand-labelled test orders were used.
```
