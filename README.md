# Navapur food delivery time

Our entry for the AI Confluence 2026 Hackathon: predict how many minutes a food order takes to arrive.

| Version | What changed | Local 5-fold RMSE (minutes) |
|---|---|---|
| Starter notebook | given by the organisers | about 17.9 |
| 1 | cleaned data and a tree model | 6.70 |
| 2 | the hidden river | 5.70 |
| 3 (this repository) | a delivery-like model, individual riders, rider-day corrections | **4.77** |

As a stricter check we hid the answers of 15,573 random training orders from **every** step, including the river and the rider search. The score on them was **4.79**.

## Reproduce our predictions

1. Put `train.csv` and `test.csv` in the `data` folder.
2. Run:

```
pip install -r requirements.txt
python run.py                # writes submission.csv, about 6 minutes on 4 CPU cores, no GPU
python run.py --hide 0.2     # the stricter check on hidden orders
```

Or [open `navapur.ipynb` in Google Colab](https://colab.research.google.com/github/Sourja99/navapur-delivery-time/blob/main/navapur.ipynb), upload the two CSV files and choose **Run all**. The notebook holds the same code and also draws the charts below.

All random seeds are fixed. Different processors or library versions can change the last decimals. We used Python 3.13, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, lightgbm 4.7.0, torch 2.16.0 and numba 0.68.1.

## How it works

| Step | File | Idea |
|---|---|---|
| 1 | `navapur/data.py` | Fix the three partners' time formats, group jittery GPS points into real places, count how busy each kitchen is |
| 2 | `navapur/river.py` | Find the river and bridges from the delays, then measure routes that must use a bridge |
| 3 | `navapur/riders.py` | Work out which rider took each order, using only the inputs |
| 4 | `navapur/timemodel.py` | Kitchen minutes + route km x minutes per km + small additions, with learned multipliers for every kitchen, rider, day and hour |
| 5 | `navapur/corrections.py` | LightGBM predicts what step 4 still gets wrong, mostly from the rider's day |
| | `navapur/pipeline.py` | Runs the steps and averages the two versions of the rider list |

Step 5 only learns from step 4 predictions made by a model that had not seen that order's answer.

## What we discovered

**1. A river with three bridges.** Nothing in the files mentions it. Trips of 2 to 4 km take 37 minutes on average when they stay on one side, 53 when they cross, and 68 when the detour is over 4 km. The bridges are near latitudes 16.445, 16.524 and 16.601.

![River](charts/river.png)

**2. Partner C records time in UTC.** Its rush hours line up with the other partners only after adding 5 hours 30 minutes.

**3. Kitchens have sudden rush hours.** Kitchen time jumps by about 30% from exactly 12:00 to 14:30 and 19:00 to 22:00. Traffic rises and falls smoothly instead.

![Rush hours](charts/rush_hours.png)

**4. Ratings reveal riders.** Rider names are missing, but every rating moves up and down by 0.06 in a wave of about nine weeks, and riders are at different points of the wave. That separates riders who look identical in the files.

![Rating waves](charts/rating_waves.png)

**5. A few riders seem to mark orders delivered early.** At least eight riders have two clear kinds of trip. On roughly two out of three trips the recorded time hardly depends on distance. We found no input that tells which trips these are, so part of this error looks impossible to remove. Unusual riders like these take 9% of orders but cause about 34% of our squared error.

![Early riders](charts/early_riders.png)

**6. Riders have a quick five hours.** Each rider travels about 17% faster in a five-hour window that starts about 1 hour 45 minutes into their busy shift.

**7. The food sometimes waits for the rider.** A rider's first order after a long break is about 3 minutes later than expected, and 4.5 minutes later when the kitchen is quick. Riders who must come from far away show the same pattern.

![First orders](charts/first_orders.png)

**8. Three evening hubs.** Orders from three clusters of restaurants take about 6 extra minutes between 18:00 and 22:00.

## What did not help

- Separating similar riders with their training delivery times as well as their movements.
- Guessing which trips will be marked early.
- Deeper or shallower trees in step 5, and a slower learning rate.

## Limits

- "Marked early" and "waits for the rider" are our explanations of the patterns. The files do not confirm them.
- The river's starting guess and the three hub locations were read off maps of training errors, then checked by cross-validation.
- We tuned the method on the same five folds that we report. The hidden-order check is there to show the effect is small.

## Rules

No outside data, no hand-labelled test orders. We used an AI coding assistant to write and test code.
