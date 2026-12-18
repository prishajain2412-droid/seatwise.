# SeatWise

AI-assisted elective bidding for universities. Working prototype for BAI 552.

## Run it

- **Colab:** open `SeatWise_prototype.ipynb`, choose Runtime > Run all, then open the `gradio.live` link.
- **Your computer:** `pip install -r requirements.txt`, then `python app.py`, then open http://127.0.0.1:7860.
- **Render:** build command `pip install -r requirements.txt`, start command `python app.py`.

## Logins

| View | ID | PIN |
|---|---|---|
| Student | DEMO1, DEMO2 or DEMO3 | 1234 |
| University | ADMIN | 2026 |

## Five-minute test

1. Sign in as DEMO1 and open **Plan my bids**.
2. Press **Find my electives**, choose four or five, then press **Plan my credits**.
3. Change a bid and watch the chance of winning change. Press **Submit my bids**.
4. Sign in as ADMIN, open **University console** and press **Close round and allocate seats**.
5. Sign in as DEMO1 again and open **My result** to see each outcome and the reason.
6. As ADMIN, press **Open next term and retrain**, then look at **Data and model**.

## What is real and what is simulated

The app, database, allocation and models all run live. The 12 past terms, the course list and the other
bidders are simulated, because no real bidding data was available. Simulated students have IDs starting `SIM-`.

On free hosting the database resets when the app restarts. Use **Reset demo data** to start again by hand.
