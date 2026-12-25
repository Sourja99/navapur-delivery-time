# Navapur food delivery time

Our entry for the AI Confluence 2026 Hackathon: predict how many minutes a food order takes to arrive.

| Version | What changed | Local 5-fold RMSE (minutes) |
|---|---|---|
| Starter notebook | given by the organisers | about 17.9 |
| 1 | cleaned data and a tree model | 6.70 |
| 2 | the hidden river | 5.70 |
| 3 | a delivery-like model, individual riders, rider-day corrections | 4.77 |
| 4 (this repository) | rider shifts, look-alike riders followed from order to order | **4.40** |

As a stricter check we hid the answers of 15,573 random training orders from **every** step, including the river and the rider search. The score on them was **4.39**, measured just before the last change, which averages eight rider splits instead of four.

## Reproduce our predictions

1. Put `train.csv` and `test.csv` in the `data` folder.
2. Run:

```
pip install -r requirements.txt
python run.py                # writes submission.csv, about 30 minutes on 4 CPU cores, no GPU
python run.py --hide 0.2     # the stricter check on hidden orders
```

Or open `navapur.ipynb` in Google Colab, upload the two CSV files and choose **Run all**. The notebook holds the same code and also draws the charts below.

All random seeds are fixed. Different processors or library versions can change the last decimals. We used Python 3.13, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, lightgbm 4.7.0, torch 2.16.0 and numba 0.68.1.

## How it works

| Step | File | Idea |
|---|---|---|
| 1 | `navapur/data.py` | Fix the three partners' time formats, group jittery GPS points into real places, count how busy each kitchen and the city are |
| 2 | `navapur/river.py` | Find the river and bridges from the delays, then measure routes that must use a bridge |
| 3 | `navapur/riders.py` | Count the riders and find each rider's weekly ratings, using only the inputs |
| 4 | `navapur/timemodel.py` | Pickup minutes + route km x minutes per km + small additions, with learned multipliers for every kitchen, rider, day and hour. Pickup waits for the food or the rider, whichever is later |
| 5 | `navapur/shifts.py` | Estimate when each rider's shift starts |
| 6 | `navapur/tracking.py` | Follow look-alike riders from order to order to see who carried what |
| 7 | `navapur/corrections.py` | LightGBM predicts what step 4 still gets wrong, mostly from the rider's day. A plain rule steadies the most erratic riders |
| | `navapur/pipeline.py` | Runs the steps. Steps 4 to 6 repeat three times, because better riders give a better model and the other way round. The final answer averages eight believable rider splits |

To keep the local score honest, everything in steps 4 to 7 that uses an order's answer runs separately for each fold, without that fold's answers. Four things are shared by all folds: the river, the spread of orders over a shift, the way the city picks a rider, and our settings. The hidden-order check covers the first three, because it hides the answers from them too.

## What we discovered

**1. A river with three bridges.** Nothing in the files mentions it. Trips of 2 to 4 km take 37 minutes on average when they stay on one side, 53 when they cross, and 68 when the detour is over 4 km. The bridges are near latitudes 16.445, 16.524 and 16.601.

![River](charts/river.png)

**2. Partner C records time in UTC.** Its rush hours line up with the other partners only after adding 5 hours 30 minutes.

**3. Kitchens have sudden rush hours.** Kitchen time jumps by about 30% from exactly 12:00 to 14:30 and 19:00 to 22:00. Traffic rises and falls smoothly instead.

![Rush hours](charts/rush_hours.png)

**4. Ratings reveal riders.** Rider names are missing, but every rating moves up and down by 0.06 in a wave of about nine weeks, and riders are at different points of the wave. That separates riders who look identical in the files.

![Rating waves](charts/rating_waves.png)

**5. Shifts.** Riders start at a few usual times, such as 6:40, 8:40, 10:45, 15:40 and 17:40, and take most orders in the hours after that. They are about 14% quicker during roughly the first six hours.

![Shift starts](charts/shift_starts.png)

![Orders over a shift](charts/shift_shape.png)

**6. The food sometimes waits for the rider.** On the first order of a shift, pickup takes at least about 15 minutes, however quick the kitchen is.

**7. Orders mostly go to the nearest rider who is free and on shift.** A rider starts the shift near home and then waits where the last customer lives. This lets us follow riders who look identical in the files.

**8. About nine riders are erratic.** On about 70% of their longer trips the ride takes roughly half the expected time, and on the rest about twice as long. We found no input that tells which trips these are, so part of this error looks impossible to remove. The eleven hardest riders carry 8% of orders but cause about 39% of our squared error.

![Early riders](charts/early_riders.png)

**9. Small delays add up.** Cash on delivery adds about a minute, crossing a bridge adds about a minute, and orders from three clusters of restaurants take about 6 extra minutes between 18:00 and 22:00.

## What did not help

- Guessing which trips of an erratic rider will be quick.
- Separate kitchen multipliers for every hour of the day, or separate traffic for every three hours of every day.
- Deeper or shallower trees in step 7, and a slower learning rate.

## Limits

- Shifts, "the food waits for the rider" and "the nearest free rider" are our explanations of the patterns. The files do not confirm them.
- The river's starting guess, the three hub locations and the usual shift starts were read off charts of the training data, then checked by cross-validation.
- For three groups of look-alike riders, order counts could not settle the number of riders. We set it by trying a few numbers and scoring training orders left out of the test (see `adjust` in `navapur/riders.py`).
- We tuned the method on the same five folds that we report, and some of those settings were chosen with all training orders in view. So the hidden-order score may still be slightly better than the real one.

## Rules

No outside data, no hand-labelled test orders. We used an AI coding assistant to write and test code.
