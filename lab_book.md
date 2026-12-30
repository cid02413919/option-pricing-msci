# Lab Book

<!--
Template for a new entry (copy and paste to the bottom):

---

## DD/MM/YYYY – Short title

**Aims:**
- ...

**Work:**

...

**Results:**

<img src="figures/name.png" width="600">

(For a second topic on the same day, use a ### subheading.)
-->

---

## 15/10/2026 – Importing data and first Black-Scholes prices

**Work:**
- Imported data from WRDS: data_import_wrds.py
- Added black scholes call function `black_scholes_call(S, K, sigma, r, t)`
- Applied `black_scholes_call(S, K, sigma, r, t)` to call data using mean implied volatility
- Noticed that using the exact implied volatility of a given call doesn't lead to a perfectly priced call. Potentially due to not taking dividends into account.

---

## 21/10/2026 – Dividends and the Merton model

**Aims:**
- Understand why using exact implied volatility doesn't lead to perfect option price, and fix if possible.

**Work:**

A potential cause of the implied volatility not matching is due to not taking into account the dividend yield. The Merton model takes dividends into account in its calculation. When I searched it up I found that European options use the Black-Scholes-Merton model to calculate the implied volatility.

**Results:**

The Merton model decreased the MSE significantly, especially for longer expiry options, however a slight mismatch remains.

<img src="figures/mse_by_expiry.png" width="1000">

---

## 27/10/2026 – Realised volatility

**Aims:**
- To implement realised vol

**Work:**

<img src="figures/real_vol_zeromean.png" width="1000">

The top one shows the zero-mean version of the realised volatility which is used more commonly. The bottom one shows the textbook definition of the realised volatility. The zero-mean is used in practice usually, we looked into the reason, it's something to do with the P&L not being accurate when you use the textbook version, but we didn't really understand it. We will implement both to compare accuracy.

We made the data importing methods so they could be imported when needed. We plotted the black-scholes using implied, historical (zero meaned), historical (demeaned) volatilities, and plotted against time.

**Results:**

<img src="figures/realised_vol_wrt_time.png" width="1000">

There is not much difference between the 2 versions of historical vol, however it can be seen that it is sometimes off from the true market price. Since they are almost identical, we can abandon the demeaned historical vol, and use just the zero-mean historical vol, which has a slightly lower RMSE:

| Vol method | RMSE ($) |
|---|---|
| zero-mean historical vol | 48.567 |
| demeaned historical vol | 48.869 |

(measured with `rmse_bs_overall.py` on 06/11/2026)

---

## 02/11/2026 – VIX volatility

**Aims:**
- To implement VIX volatility using black scholes model and compare to realised vol

**Work:**

<img src="figures/beta_VIX.png" width="1000">

**Results:**

<img src="figures/VIX_implied_realised_vol_bs.png" width="1000">

---

## 02/11/2026 – Plotting per sector

**Aims:**
- To be able to plot per sector

**Work:**

We don't have European options of sectors grouped, so we will use American ones instead. Apparently the European ones are too illiquid to be reliable anyways.

<img src="figures/Screenshot 2026-11-02 162020.png" width="1000">

There is no index options data available for certain sectors after 2019, therefore we have to use the ETFs instead. We will have to state the approximation of American options as European options.

### Dividend rate for ETFs

The dividend rate isn't available for ETFs, so we need to calculate it ourselves. Dividend rates for European index options that we have been using until now use CP parity, to calculate the implied dividend rate from the market prices. This contains the market prices so technically if used, it is a circular argument. That means that the prices we have done so far have been circular arguments.

Another way to calculate the dividend rate is by using the past dividends, and assume that it will be the same for the lifetime of the option. This can be:
- **Continuous:** measure the total dividends paid in the last year, divide by the current stock price and convert to continuous compounding: q = ln(1 + D/S)
- **Discrete:** assume the dates and amounts of the dividends paid last year will be the same this year, so calculate the dividends that are suggested to be paid within the lifetime of the option, take away from the stock price, and calc option price using q = 0

We will use the continuous dividend, as it is easier to calculate. We may also want to consider lagging the q used for the previous calcs on the SPX, to stop it from being circular.

---

## 03/11/2026 – Numerical justification for volatility method

**Aims:**
- To obtain numerical justification for volatility method

**Work:**

"The importance of the loss function in option valuation", states that:
1. Models should be trained and evaluated on the same loss function (or quantified error), otherwise it will result in a suboptimal model.
2. When comparing models we should use the same loss function to compare throughout.

<img src="figures/error_types.png" width="1000">

Christoffersen & Jacobs found that parameters chosen to minimise squared dollar errors also perform reasonably well when judged by other error measures. We will use the RMSE as it shares the benefits of the MSE but is easier to interpret.

**Results:**

<img src="figures/vol_methods_3_loss_funcs.png" width="1000">

<img src="figures/vol_method_3_loss_function_moneyness.png" width="1000">

---

## 06/11/2026 – Choosing the error measure

**Aims:**
- To decide what error to use

**Work:**
### Errors wrt option price

Dimitri in our 3rd meeting suggested investigating what the different error quantifying methods measure. We first measure the errors wrt the option price:

<img src="figures/errors_wrt_optionp.png" width="1000">

The RMSE starts lower, and increases with the options price, whereas the MAPE does the opposite. This is as expected as for the same absolute error, the percentage error will be greater for smaller option prices than greater option prices.

We will use RMSE as the value to compare different option pricing approaches, and to train our ML selector. This is because MSE is the industry standard, so it is easy to compare to other papers. We could also do the whole project but with Median Abs, and compare to RMSE, if we have enough time.

### Sampling dates

I changed the code from taking options from the first day of every month, to taking data from every Wednesday, but if Wednesday is a holiday then take Tuesday instead. I chose Wednesday because it is the least likely day to be a holiday, which allows consistency. This means other literature uses this as well making the results more comparable.

### RMSE by sector

I noticed that the RMSE was much greater for the SPX than the sector ETFs:

<img src="figures/rmse_by_sector.png" width="1000">

This is mainly due to the SPX being a lot more expensive than the ETFs. Which is proven by the MPE (mean percentage error):

<img src="figures/mpe_wrt_sector.png" width="1000">


THIS GRAPH IS WRONG AS IT TREATS AMERICAN OPTIONS WITH DIVIDENT PAYMENTS BEFORE EXPIRY AS EUROPEAN OPTIONS.


The errors can be seen to be a lot closer, however the SPX error is still greater, suggesting that the SPX being more expensive doesn't fully account for the difference in error.

### Dividends, q, for American options

**SPX:** hundreds of companies go ex-dividend on different days, so dividends trickle out almost every day. Treating them as a smooth, continuous yield q is a fair approximation, and this is how q, the value we import, is treated when being computed.

**Sector ETFs & Stocks:** dividends come in four lumps a year, on the Monday after the third Friday of Mar/Jun/Sep/Dec, just after the quarterly option expiry. The options are American so the Black-Scholes formula should not work, however if we choose a period of time in which there are no dividend payments, for a call option, then the Black-Scholes formula can be used.

<img src="figures/bs_american.png" width="1000">

Figure shows the implied volatility being plugged into the Black-Scholes model working near perfectly, despite the option being American. This is due to choosing a call option during a time when there are no dividend payments.

## 15/11/2026 – Working on Heston Model

**Aims:**
- To understand what the Heston model code is doing better

**Work:**
- Got claude to simplify the code slightly

My understanding of the Quad method:

What the code is doing, is fourier transform with a negative sign in the exponent (the usual convention is to call this a forward fourier transform), on the characteristic function, to give the probability distribution function, which can be used to give a price.

The charateristic function is the FT of the pdf (or IFT depending on how you define it, it has a positive exponent). Starting from the Heston PDE, if you sub in a ansatz (inspired from the black-scholes model solution), which is a function of 2 pdfs, and sub it into the heston PDE, you get 2 PDEs for the 2 pdfs. There is a theorem (Feynman–Kac theorem) that states that the characteristic function should also obay the same PDEs. Therefore you can sub in the characteristic functions into the PDEs. Then by guessing the form of the solution, you can reduce the PDEs into ODEs, and solve for the characteristic functions. Then you need to Inverse FT the 2 characteristic functions to get the option price (or forward ft depending on ur definition, its negative exponent).

---

## 16/10/2026 – Comparing the Heston model to the Black-Scholes model

**Aims:**

- To quantify the errors of the Heston model so that it can be compared to the BS model
- To produce figures of the Heston model error wrt time, maturity, moneyness, option price, and sector
- To implement code which allows us to price individual stocks
- To research ML models

**Work:**

I found out that 2025-08-29 is the last day that wrds has options data

**Results:**

<img src="figures/option_price_wrt_t_108105_162618361.png" width="1000">

The Heston model can be seen outperforming the VIX Black-Scholes model. Over the whole lifetime of the S&P 500 index option.


<img src="figures/heston_compared_wrt_maturity.png" width="1000">

The Heston model can be seen outperforming the 3 Black-Scholes approaches for all maturities.


<img src="figures/heston_compared_wrt_moneyness.png" width="1000">

The Heston model can be seen outperforming the 3 Black-Scholes approaches for all moneyness values.


<img src="figures/heston_compared_wrt_optionp.png" width="1000">

The Heston model can be seen outperforming the 3 Black-Scholes approaches for all option price values.


<img src="figures/heston_compared_wrt_sector.png" width="1000">

The Heston model can be seen outperforming the 3 Black-Scholes approaches for all sectors. The results in this figure, suggest that VIX is the least accurate of the 3 volatility methods for many of the sectors. This dissagrees with the previous results in which the VIX was the best out of the vol methods, except for energy, and consumer staples. This change in results could be due to the change in the dates measured, or potentially due to now only options that dont overlap with the dividend exdate are considered.



**Overall pricing error, SPX, 2023 (weekly, Wednesdays)**

| Method | RMSE ($) |
|---|---:|
| Heston (calibrated on previous day) | 16.07 |
| Black–Scholes, VIX | 26.78 |
| Black–Scholes, zero-mean historical vol | 33.96 |
| Black–Scholes, GJR-GARCH vol | 34.28 |


<img src="figures/option_price_wrt_t_107525_162433831.png" width="1000">

The Heston model prediction vs the market prices for Microsoft stocks. I did plot the VIX vol Black-Scholes prediction here, as it is more complicated to implement the VIX for non S&P 500 indices.

---

## 17/11/2026 – Phase 1: Machine Learning Baseline with Random Forest (ai written)

**Aims:**
- Implement the first machine learning baseline for option pricing using a Random Forest.
- Formulate a scale-invariant prediction target that remains valid as the underlying index moves to new price levels.
- Build a non-leaking feature pipeline using today's observable market parameters alongside prior volatility expectations.
- Establish an expanding-window walk-forward validation strategy to benchmark against Black-Scholes and Heston.

**Work:**

### Why Start with Random Forest?
Before testing complex architectures like neural networks or boosting, Random Forest serves as the standard, robust benchmark for non-linear regression on tabular financial data:
1. **No feature scaling needed:** Unlike neural networks, decision trees are invariant to monotonic transformations and do not require normalization or standardization of inputs with different units (e.g. strike in dollars vs time in years).
2. **Handles non-linear relationships:** The volatility surface exhibits pronounced smile/skew curvature that linear models cannot capture; tree splits naturally partition the moneyness-maturity space into localized regimes.
3. **Robust against overfitting (Bagging):** By training 100+ trees on random bootstrap subsets of options and random feature subsets, individual tree errors cancel out when predictions are averaged.

### Target Formulation: Normalized Price ($C / S$)
If a model is trained directly on dollar option prices, it encounters a major breakdown:
- In early 2023, the S&P 500 traded near 3,800; by late 2023, it traded above 4,750.
- Decision trees are partition-based step functions and **cannot extrapolate** beyond the range of target values seen in training.
- By dividing the option mid-price by today's spot price ($C / S$), an at-the-money call looks economically identical whether the index is at 3,800 or 4,800. Dollar prices are recovered at inference simply by multiplying by today's spot: $\widehat{\text{Price}} = \widehat{y} \times S$.

### Feature Selection and Preventing Look-Ahead Leakage
We use all contract specifications known **today**:
- **Today's contract terms:** Today's strike $K$, today's spot price $S$, today's time to maturity $T$, today's risk-free rate $r$, and today's dividend yield $q$.
- **Moneyness:** $K / S$ and forward moneyness $\ln(K / F)$, where $F = S e^{(r-q)T}$.
- **The Look-Ahead Trap:** Quoted implied volatility (`impl_volatility`) in WRDS is calculated from today's closing option price. Giving today's IV to the model gives it the answer. Therefore, volatility information is strictly lagged by 1 week (`iv_lag`).
- **Surface Imputation (k-d Tree):** When options with new strikes or expiries are listed mid-year, they have no quote from the prior week. We use a 2D spatial `cKDTree` on $(\ln(K/F), \sqrt{T})$ to find the nearest option quoted last week and use its IV as an anchor, setting `is_new = 1`.

### Walk-Forward Cross-Validation
A standard random 80/20 train/test split is invalid for options data because options quoted on the same day share the same macro environment, spot price, and interest rates. Randomly splitting options across the same day leaks contemporaneous cross-sectional information into the test set. Instead, we use an expanding-window walk-forward test: training strictly on past months to predict the next month.

**Limitations of Random Forest:**
While Random Forest establishes a reliable baseline, bagging trains trees independently. If trees systematically misprice deep out-of-the-money options, averaging them does not fix the bias. This motivates moving to Gradient Boosted Decision Trees in Phase 2.

---

## 17/11/2026 – Phase 2: Gradient Boosted Trees for Option Pricing (HistGradientBoosting / LightGBM) (ai written)

**Aims:**
- Advance from independent-tree bagging (Random Forest) to sequential error-correcting **Gradient Boosted Decision Trees (GBDT)**.
- Price **both calls and puts** simultaneously in a single model using contract indicators and signed delta.
- Verify that today's contract parameters ($S, K, T, r, q$) are fully leveraged while strictly lagging volatility to prevent leakage.
- Build a drop-in `predict_chain(df)` function matching `heston_price_chain` to compare directly against Heston and Black-Scholes in `comparing_models`.
- Serialize the trained production model to disk (`.joblib`) for zero-overhead inference.

**Work:**

### Boosting vs. Bagging (Why Gradient Boosting Wins)
- **Random Forest (Bagging):** Trees are built in parallel and vote independently. They do not communicate or learn from each other's mistakes.
- **Gradient Boosted Trees (Boosting):** Trees are trained **sequentially** like a team of editors. Tree 1 makes a baseline prediction. Tree 2 is trained specifically to predict the *residual errors* (mistakes) of Tree 1. Tree 3 corrects Tree 2, and so on.
- Each tree takes a small step (controlled by a learning rate $\eta = 0.08$) in the direction that minimizes squared dollar error. This systematically drives down residual pricing bias across tricky regions of the volatility smile.

### Why `HistGradientBoosting`?
Classic gradient boosting algorithms check every unique floating-point value for split points, which is prohibitively slow for datasets with hundreds of thousands of option quotes. `HistGradientBoostingRegressor` (scikit-learn's implementation of the LightGBM algorithm) discretizes continuous features into 256 integer bins (histograms). This speeds up tree construction by $10\times$ to $20\times$ while acting as a natural regularizer against market quote noise.

### Feature Pipeline: Today's Contract State + Lagged Volatility
To address any confusion regarding what data is used:
1. **Observable TODAY (Used fully by the model):**
   - $S$ (Today's spot price of the index).
   - $K$ (Today's strike price).
   - $T$ (Today's time to maturity in years).
   - $r, q$ (Today's risk-free rate and dividend yield).
   - `moneyness` ($K / S$) and `log_mF` ($\ln(K / F)$ where $F = S e^{(r-q)T}$).
   - `is_call` (1 for Call, 0 for Put).
   - `spot_ret` (1-week log return up to today: $\ln(S_t / S_{t-1})$).
   - Final dollar conversion: $\widehat{\text{Price}} = \widehat{y} \times S_{\text{today}}$.
2. **Lagged from Last Week (To prevent look-ahead leakage):**
   - `iv_lag`: The option's implied volatility from the previous week (with contract-specific call/put k-d tree interpolation for newly listed options).
   - `delta_lag`: Black-Scholes delta computed using **today's** $S, K, T, r, q$, evaluated with *last week's* IV. For calls, $\Delta \in [0, 1]$; for puts, $\Delta \in [-1, 0]$. This signed delta smoothly conveys both moneyness and option direction in a single continuous feature.
   - `atm_iv_lag`: The median IV of ~1-month ATM options from last week (market fear gauge).

### The Three Target Formulations & The Black-Scholes Benchmark

Initial testing of the direct normalized price ($C/S, P/S$) across all 732,904 options (both calls and puts) yielded an informative result:
- $R^2 = 0.9983$ (explains 99.8% of market variance)
- Yet GBM RMSE was **$\$23.69$**, whereas the Lagged Black-Scholes Benchmark achieved **$\$6.71$**.
- By contrast, `random_forest.py` had an RMSE of $\approx \$9$.

**Why did this discrepancy occur?**
1. **Calls-Only vs. Calls + Puts:** `random_forest.py` evaluated **calls only** (~350k quotes). For calls, price monotonically decreases with strike. Puts slope in the opposite direction and have massive intrinsic dollar values (\$1,000+) at high strikes. Combining both doubled the difficulty of the function to be learned.
2. **Tree Capacity (Leaf Count):** `RandomForestRegressor` ran with `max_depth=None` and `min_samples_leaf=5`, allowing each tree to grow thousands of leaves (nearly 1,000,000 total split regions). In contrast, standard GBM initialized with only 31 leaves, which underfit a 730k-row combined call/put dataset.
3. **The Step-Function Error on Deep In-The-Money Options:** In options, Black-Scholes guarantees exact linear intrinsic value ($S - Ke^{-rT}$). Deep ITM options have Vega $\approx 0$, so even with last week's IV, Black-Scholes prices them with almost $\$0.00$ error. A decision tree, however, outputs flat step-functions. An error of just 0.5% in normalized space on a \$1,000 option produces a **$\$22.50$ error on a single option**, heavily inflating RMSE.

**The Solution: Three Supported Target Formulations in `gbm.py`:**
To resolve this and provide a rigorous comparison, `gbm.py` was structured with a `METHOD` switch (`"price_over_S"`, `"residual"`, `"iv"`, or `"all"` to run all three):
1. **Direct Normalized Price (`price_over_S`):** Fits $y = \text{mid} / S$; $\widehat{\text{Price}} = \widehat{y} \times S$. Learns everything from scratch.
2. **Residual over Black-Scholes (`residual`):** Fits $y = \text{mid} - \text{benchmark\_price}$; $\widehat{\text{Price}} = \text{benchmark\_price} + \widehat{y}$. Black-Scholes handles intrinsic value and discounting analytically; the tree only learns the small $\$1–\$3$ smile/skew residual.
3. **Implied Volatility (`iv`):** Fits $y = \sigma_{\text{implied}}$; $\widehat{\text{Price}} = \text{BlackScholes}(S, K, \widehat{\sigma}, r, T, q)$. By feeding the predicted volatility through the analytical Black-Scholes formula, put-call parity and intrinsic value bounds are 100% mathematically guaranteed by construction.

### Key Observations & Conceptual Insights:

1. **Why BS Benchmark Achieves $\$6.71$ Here vs. $\$26–\$34$ in `comparing_models`:**
   - Both use the **identical** pricing functions (`black_scholes_call` and `black_scholes_put` from `bs_funcs.py`).
   - In `comparing_models`, Black-Scholes used a **flat volatility** across all strikes (VIX $\approx 17\%$, or 60-day historical vol $\approx 15\%$). A flat volatility has zero smile or skew, leading to large errors on out-of-the-money and in-the-money options.
   - In the ML benchmark, Black-Scholes is given **`iv_lag`** (each contract's own market implied volatility from 7 days ago). Because market implied volatility is highly persistent over short periods, last week's smile already captures ~95% of real market pricing, creating an exceptionally strong baseline.

2. **Why Residual vs. IV Formulation Varies Across Models:**
   - **Residual Method:** Directly optimizes squared dollar error ($(\text{Price} - \widehat{\text{Price}})^2$). Random Forest averages 100 unconstrained trees (nearly 1,000,000 total partitions), creating an inherently smooth blend that excels at direct dollar residual fitting on calls.
   - **IV Method:** Minimizes error in volatility space ($(\sigma - \widehat{\sigma})^2$). When decoded through Black-Scholes, options with low sensitivity to volatility (deep ITM and OTM options with Vega $\approx 0$) naturally damp out the tree's step errors to $\$0.00$. Black-Scholes acts as a non-linear "shock absorber", which is especially advantageous for gradient boosted trees pricing both calls and puts.

### Deliverables & Interface:
- Standalone execution script: `source/ML_models/gbm.py` (with `METHOD` and `CP_FILTER` controls at the top).
- Walk-forward test over March–December 2023 with monthly tracking of Call, Put, and Combined RMSE against the Black-Scholes benchmark.
- Standardized `predict_chain(df, method="residual", model)` function matching `heston_price_chain(df, params_by_date)`.
- Serialized production models saved to `source/ML_models/saved/gbm_{method}_model.joblib`.
- Diagnostic scatter plots saved to `figures/gbm_{method}_vs_market.png`.

**Limitations and Next Step (Phase 3):**
Decision trees create piecewise-constant step functions, meaning the predicted pricing surface is composed of flat local tiles rather than an infinitely smooth surface. This causes jagged numerical derivatives (Greeks like Gamma). In Phase 3, we move to **Multi-Layer Perceptrons (MLPs)** and neural networks to produce continuous, differentiable surfaces, laying the groundwork for Physics-Informed Neural Networks (PINNs).

## 17/10/2026 – Random Forests

**Aims:**

- To implement the random forest model

**Work:**

We calculated the errors and the feature importances for the S&P 500 model over 2023 wednesdays. Each month is used as the test data, and then the average error is taken over all the months.

    `model = RandomForestRegressor(
        n_estimators=100,      # number of trees in the forest
        min_samples_leaf=5,    # each leaf must contain at least 5 options (stops overfitting)
        n_jobs=-1,             # use all CPU cores
        random_state=0,        # makes the results repeatable
    )`

**Results:**

RMSE:9.24

Feature importance (higher = more useful):
  log_mF      0.971
  moneyness   0.021
  T           0.005
  delta_lag   0.003
  iv_lag      0.000
  r           0.000
  spot_ret    0.000
  atm_iv_lag  0.000
  q           0.000
  is_new      0.000

I tried removing log_mF and got the following:

  RMSE:                10.67

Feature importance (higher = more useful):
  moneyness   0.968
  delta_lag   0.016
  T           0.015
  iv_lag      0.000
  spot_ret    0.000
  r           0.000
  q           0.000
  atm_iv_lag  0.000
  is_new      0.000

  This suggests that the main reason that log_mF is so high, is because it contains information of the moneyness, and after it got removed, the forest started using the moneyness directly. Hence why it shot up in importance.

  To check this I removed the moneyness too and go the following:

  RMSE:                108.62

Feature importance (higher = more useful):
  iv_lag      0.746
  T           0.184
  delta_lag   0.061
  atm_iv_lag  0.003
  is_new      0.002
  r           0.001
  spot_ret    0.001
  q           0.000

  The root mean square blew up suggesting that the information of the moneyness of the option is key to pricing the option accuratly.

  I added a hyperparameter optimiser:

 ` search = RandomizedSearchCV(
    RandomForestRegressor(random_state=0),
    param_options,
    n_iter=20,                               # try 20 random combinations
    cv=TimeSeriesSplit(n_splits=3),
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    random_state=0,
)`

this reduced the RMSE to: 9.13

---

## 19/11/2026 – lagged IV Black–Scholes model

**Aims:**
- Implement the lagged IV Black–Scholes model, and compare it to the other Black_Scholes models and the Heston model.

**Work:**

Implement the lagged IV Black–Scholes model: when past implied volatilities are used to predict todays volatility, which is then used in the Black-Schole model to predict a price.

We will first implement the following:
- Uses the same options, previous trading days implied volatility. If the previous day does not exist, then that option will not be used.

**Results:**

<img src="figures/lagged_iv_optionp_wrt_t_108105_169092814.png" width="1000">
Followed option 169092814 from 2025-06-23 to expiry 2025-10-31. The ad hoc BS can be seen outperforming all other vol estimation methods for this option.

<img src="figures/lagged_iv_wrt_maturity.png" width="1000">
Ad Hoc BS outperforms the Heston model for all maturities.

<img src="figures/lagged_iv_wrt_moneyness.png" width="1000">
Ad Hoc BS outperforms the Heston model for all moneyness.

<img src="figures/lagged_iv_wrt_optionp.png" width="1000">
Ad Hoc BS outperforms the Heston model for all option prices.

<img src="figures/lagged_iv_rmse_by_sector.png" width="1000">
For 2023 the Ad Hoc outperforms the Heston for all sectors except energy. the energy sector is known to be bery volatile, which makes me think that the Ad Hoc perhaps doesnt perform well for volatile (or perhaps high vol of vol) options.

To test this I did the Ad Hoc on volatile individual stock options.

<img src="figures/lagged_iv_optionp_wrt_t_213392_149566152.png" width="1000">
Its not obvious which model does better. This was a stock that i read online is known to be volatile.

However even on this stock, for 2023 overall the Ad Hoc method outperformed the Heston

**MSE ($):**

Black–Scholes  (previous day's implied vol): 1.764

Heston (calibrated on previous day): 2.161


The lagged IV Black-Scholes model was an interesting result. However we are looking into option pricing models with the purpose of pricing illiquid options. The lagged IV Black-Scholes model uses past market prices to estimate todays IV, however for illiquid options, the past market prices are unreliable. Therefore even if the lagged IV Black-Scholes model performs well for liquid options, it is not fit for our project.


---

## 23/11/2026 – Understanding the Heston code

**Aims:**
- To understand how the Heston code we implemented works

**Work:**

The 5 parameters:

v0	How volatile the market is right now

theta	The "normal" long-run volatility level it drifts back to

kappa	How fast it drifts back to normal (big means fast)

sigma_v	How jumpy the volatility itself is ("vol of vol")

rho	How the price and volatility move together. It is usually negative: when the 
market falls, volatility shoots up. This is what creates the volatility smile/skew.

The calibration process finds the best parameters.

What the code does:

Step 1: Get yesterday's options (_load_previous_day_chains)

Step 2: Clean the data (prepare_wrds_chain, calibrate_heston_day)

It throws away the following options because it would "confuse the fit" apparently:

options nobody has traded or held,
options with a zero bid, or a bid above the ask,
options with fewer than 7 days left,
options with a strike outside 80%–120% of the stock price, or more than 1 year to expiry.

Step 3: Make a sensible first guess (init_guess_from_market)
The code makes an initial guess for the parameters based on the data:

v0 ≈ implied vol of the shortest at-the-money option (the market's view of "now")
theta ≈ implied vol of the longest at-the-money option (the market's view of "normal")
kappa comes from how quickly vol changes between short and long expiries
rho comes from the skew: if out-of-the-money puts have higher IV than calls, rho is more negative
sigma_v just starts at 0.5

Step 4: Calibrate (calibrate_heston)


This is a loop that the optimiser (scipy least_squares) runs for you:

Take the current 5 parameters.
Use Heston to price every option in yesterday's chain.
Compare each model price with the market mid price. (whenever the feller condition is violated, how much its violated by * 5 is added to the list of residuals fed into scipy least_squares)
Adjust the parameters to make the errors smaller.
Repeat until it can't do any better.

Step 5: Price today's options (heston_price_chain)


---

### Why Heston over SABR

Both **Heston** and **SABR** are standard stochastic volatility models, but Heston is the better choice for this project:

- **Whole-surface vs. per-expiry calibration:** Heston models mean-reverting variance globally with **5 parameters per day** ($\kappa, \theta, \sigma_v, \rho, v_0$) across all strikes and maturities simultaneously. SABR has no mean reversion and is calibrated **separately to each expiry slice** (3–4 parameters per expiry), which would require dozens of parameters per day plus ad-hoc maturity interpolation when pricing next-day options out-of-sample.
- **Exact across long maturities and deep wings:** Heston's characteristic function and Carr–Madan FFT are exact for its SDE across our full evaluation range (7–730 days, moneyness $0.5$–$1.5$). Hagan's SABR formula is an asymptotic approximation that degrades for long maturities ($T > 1$ year) and deep OTM strikes, where it can produce negative implied probability densities (butterfly arbitrage).
- **Equity-index dynamics:** SPX and equity ETFs exhibit strong volatility mean-reversion and clustering—features built directly into Heston ($\kappa(\theta - v_t)$), whereas SABR was designed primarily for interest rates and FX.
- **Fairer benchmark & direct thesis extensions:** Comparing a 5-parameter global Heston model against Black–Scholes and ML models gives a clean complexity hierarchy. It also connects directly to our planned extensions: **Rough Heston** (`rough_heston.py`, which fixes Heston's flat short-dated skew) and a **Heston-informed PINN** (using the global Heston PDE).

---

## 28/11/2026 – Understanding the motivation for the project

Predicting an option's market price from past information and a given future stock price has uses such as hedging (short horizons, making a riskless portfolio e.g. the Black-Scholes derivation PF) and risk scenarios (longer horizons, if the stock price is this in the future then how much is my option worth?). 

There are many models that can do this, however some are more accurate in some conditions than others. Therefore we aim to find the conditions in which models outperform each other, and build an ML model that can choose between them, creating an even more accurate model.

---

## 29/11/2026 – Plotting how the RMSE of lagged IV BS changes with lag, and implementing and comparing ML models

**Aims:**
- Produce a plot of how the RMSE of lagged IV BS changes with how much the IV is lagged by.
- Implement RF for individual stocks and plot how the error changes under different regimes.

---

**Work (A1):**

Created file `lagged_iv_rmse_wrt_lag.py`, which plots the RMSE of the lagged IV BS model for different lags. The lags are grouped by how many calander days ago the IV of the option was taken from. The code uses wednesdays and tuesday data only, and only uses tuesdays when the wednesday is a holiday.

**Results (A1):**

<img src="figures/lag_IV_wrt_lag.png" width="1000">
The error can be seen increases as the lag increases as expected. IV changes with time, the more time, the more change, therefore more error.

---

**Work (A2):**

Potential things the ML models could predict:

- price_over_S
- bs_correction
-> (for all of the vol prediction methods)
- Heston correction
- impl_volatility
-> (could have the different vol prediction methods as features)
- impl_volatility_correction
-> (predicting the correction to all of the volatility prediction methods)

If the correctin predicting ML models improve the accuracy of the original predictions, will depend heavily on if there is a pattern to the residuals of the original predictions.

How to split the training/test data is an important aspect that needs to be decided. Since we are only pricing options that dont overlap with dividend exdates, we could test the data on one quarter of the trading year (since the exdates are quarterly generally), and train the ML models on the 4 quarters preceeding that. This would make the training: testing split roughly 8:2.

Actually the idea above doesnt work because companies set there exdates seperatly, so there is no standardised exdate.

Instead for now, for the purpose of comparing ML models we will just train on the first 10 months, and test with the last 2 months of 2023.

We want to use data of all options of individual stocks in the S&P 500, that however do not overlap with an exdate. And we want to train the ML models on a range of future prices. 

decided to work on the random forest before the others.

Random Forest Training Process:

1. Use the S&P 500 trading calendar to get every market trading day from START to END.
2. On each trading day, find stocks that were S&P 500 constituents on that date and randomly sample up to `SAMPLE_PER_DATE` call options across those stocks.
3. Keep only options with valid quotes, and exclude any option whose life overlaps a regular dividend ex-date.
4. For each sampled option, find its later quotes in the same date range. Randomly select one quote after the sampling date, no later than the option's expiry or END. Skip the sample if no eligible later quote exists.
5. Build one training example from the original quote and the selected future quote. The model inputs are today's spot-to-strike ratio, the future spot-to-strike ratio, days remaining to expiry on the future date, and today's implied volatility. The target is the future mid-price divided by strike. Strike and days ahead are kept as metadata, not model inputs.
6. Fit a random forest with 200 trees and a minimum leaf size of 10 using all generated examples. This training script does not make a test split or calculate test accuracy.
7. Save the fitted model to `source/ML_models/saved/random_forest_indv_stocks.joblib` for loading in other scripts.

**Results (A2):**

<img src="figures/RF_indv_stocks.png" width="1000">

Trained from January 1 to October 31, 2023, 500 samples per date. Tested from 2023-11-01 to 2023-12-31, 1000 samples per date.

Sampled options after filtering: 39,582

RMSE: $4.2145


---

## 30/11/2026 – Neural network for individual stocks

**Aims:**
- Implement a neural network for individual stocks, trained on the same sampled data as the random forest so the two can be compared.

**Work:**

Created file `neural_net_indv_stocks.py`.

Neural Network Training Process:

1. Sample the training data in exactly the same way as the random forest, using `load_quotes` and `make_training_data` imported from `random_forest_indv_stocks.py`.
2. Use the same inputs as the random forest: today's spot-to-strike ratio, the future spot-to-strike ratio, days remaining to expiry on the future date, and today's implied volatility. The target is the future mid-price divided by strike.
3. Standardise every input and the target to mean 0 and standard deviation 1. Unlike trees, neural networks are sensitive to the scale of their inputs: days to expiry (in the hundreds) would otherwise swamp the ratios (around 1). The means and standard deviations are saved so predictions can be converted back to prices.
4. Build a small fully connected network: 4 inputs → 64 neurons → 64 neurons → 1 output, with ReLU activations between layers (ReLU is a choice of an activation function, which is what allows neural networks to predict non-linear relationships).
5. Train for 50 epochs (50 full runs through the data) with the Adam optimiser (this is a method of gradient descent, which keeps track of mean gradient, and mean square gradient, which updates the weights instead of the individual gradients, which gives the updates "momentum". learning rate 0.001), minimising mean squared error. In each epoch the rows are shuffled and the weights are updated after each batch of 256 examples. The average loss is printed after every epoch.
6. Save the network weights and the scaling constants to `source/ML_models/saved/neural_net_indv_stocks.pt` for loading in other scripts. To predict a price, scale the features, run them through the network, undo the target scaling, and multiply by strike.

**Results:**

<img src="figures/random_forest_neural_network_indv_stocks_rmse_by_feature.png" width="1000">

Test dates: 2023-11-01 to 2023-12-31

Sampled options with a future quote: 39,616

Random forest RMSE: $3.6890

Neural network RMSE: $4.5307


---

## 01/12/2026 – Comparing ML models to lagged IV Black-Scholes

**Aims:**
- Compare the random forest, neural network, their lagged IV BS correction versions, and the plain lagged IV BS model on the same test data.

**Results:**

<img src="figures/random_forest_neural_network_rf_bs_correction_nn_bs_correction_lagged_iv_bs_indv_stocks_rmse_by_feature.png" width="1000">

Test dates: 2023-11-01 to 2023-12-31

The plain lagged IV BS model has the lowest RMSE in almost every bucket. The BS correction models (RF and NN) are close to it but slightly worse, so the ML correction is not improving on lagged IV BS. The random forest and neural network that predict the price directly are clearly worse, especially for expensive, long-dated, and deep in-the-money options.

Sampled options with a future quote: 39,586

Random forest RMSE: $3.7241

Neural network RMSE: $4.5183

RF BS correction RMSE: $1.9342

NN BS correction RMSE: $1.8041

Lagged IV BS RMSE: $1.6734

Random forest feature importance:

spot_to_strike_future        0.9793

spot_to_strike_today         0.0198

days_to_expiry_future        0.0008

iv_today                     0.0001

---

## 07/12/2026 – Comparing ML models to sticky strike

Sampled options with a future quote: 39,602

Random forest RMSE: $3.7142

Neural network RMSE: $4.4326

RF BS correction RMSE: $1.9636

NN BS correction RMSE: $1.8511

RF IV RMSE: $2.0226

NN IV RMSE: $1.8337

Lagged IV BS RMSE: $1.7434

<img src="figures/random_forest_neural_network_rf_bs_correction_nn_bs_correction_rf_iv_nn_iv_lagged_iv_bs_indv_stocks_rmse_by_feature.png" width="1000">

Random forest feature importance:

spot_to_strike_future        0.9793

spot_to_strike_today         0.0198

days_to_expiry_future        0.0008

iv_today                     0.0001

RF BS correction feature importance:

spot_to_strike_future        0.4542

spot_to_strike_today         0.2486

iv_today                     0.1745

days_to_expiry_future        0.1227

RF IV feature importance:

iv_today                     0.6392

spot_to_strike_future        0.1929

days_to_expiry_future        0.1592

spot_to_strike_today         0.0088

---

## 21/12/2026 – New neural network architecture

**Aims:**
- Change all four individual-stock neural networks (price, BS correction, IV, IV correction) to a larger network.

**Work:**

Changed in every neural network file:

| | Before | Now |
|---|---|---|
| Hidden layers | 2 × 64 neurons | 3 × 80 neurons (fully connected, feedforward) |
| Hidden activation | ReLU | Sigmoid |
| Output layer | Linear | Linear |
| Weight initialisation | PyTorch default | Glorot uniform (biases start at 0) |
| Batch size | 256 | 512 |
| Epochs | 50 | 4000 |

The optimiser (Adam, learning rate 0.001), loss (mean squared error) and input/target scaling are unchanged. The loss is now printed every 100 epochs instead of every epoch.

### S&P 500 index neural network

Created `neural_net_iv_correction_spx.py`: the IV-correction neural network, but trained and used only on S&P 500 index (SPX) call options.

- Same network as above (3 × 80 sigmoid layers, Glorot uniform, batch size 512) and the same features.
- 2000 epochs instead of 4000.
- Training data: 1000 randomly sampled SPX calls per trading day, from 01/01/2022 to 31/10/2023 (about 8,200 usable SPX calls per day, so this is about 12% of them).
- The index pays dividends, so Black-Scholes uses the S&P 500 dividend yield from OptionMetrics (`optionm.idxdvd`, about 1.2%) instead of removing options over ex-dividend dates.
- The script prints the total run time at the end.

**Results:**

Compared the S&P 500 network with sticky strike (Black-Scholes using today's IV, with the dividend yield) using `test_ml_models_spx.py`. Test dates: 01/11/2023 to 31/12/2023, 39,813 sampled SPX options with a future quote.

| Model | RMSE | Mean error (predicted − market) |
|---|---|---|
| NN IV correction | $5.26 | −$0.05 |
| Sticky strike | $6.35 | −$3.08 |

<img src="figures/nn_iv_correction_sticky_strike_spx_rmse_by_feature.png" width="1000">

The neural network beats sticky strike overall, and has almost no bias, while sticky strike underprices by about $3 on average. The network is better for near-the-money options and for longer gaps between the pricing days, but sticky strike is better for deep out-of-the-money options (moneyness below about 0.95), options very close to expiry, and when pricing only 1–5 days ahead.

---

## 29/12/2026 – Find the Sticky Strikes weakness

**Aims:**
- To find the conditions in which the Sticky Strike models errors are largest.

**Work:**
- The sticky strike model assumes that the implied volatility doesnt change, therefore we predict it to be least accurate when the implied volatility makes large jumps.

Created `sticky_strike_error_wrt_spot_return.py`, which plots the RMSE of the sticky strike model against the spot return, (future spot − today's spot) / today's spot.

- S&P 500 calls and puts, 01/01/2021 to 31/12/2023.
- On each Wednesday, 2000 options are picked at random, each with a random later trading day before expiry.
- Each option is priced on that later day with Black-Scholes, using the implied volatility from the Wednesday.
- Options with no usable quote on the later day are dropped (about 15%).

**Results:**

Overall RMSE: $12.21, over 265,550 options.

<img src="figures/sticky_strike_error_wrt_spot_return_spx.png" width="700">

| Spot return | RMSE | Options |
|---|---|---|
| −20% | $17.67 | 295 |
| −10% | $14.57 | 4,058 |
| 0% | $7.11 | 62,188 |
| +10% | $22.27 | 6,472 |
| +20% | $34.70 | 492 |

The error is smallest when the spot price has barely changed, and grows as it moves in either direction, more steeply for positive returns.

**Disclaimer:** the outer data points have few options contributing to them, so they are unreliable. Below −22% and above +24%, each point has 54 options or fewer, and some have only 1 or 2.
