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

*(Note: `mpe_wrt_sector.png` treats American ETF options crossing ex-dividend dates as European; see the dividend-free sector comparisons below instead.)*

### Dividends, q, for American options

**SPX:** hundreds of companies go ex-dividend on different days, so dividends trickle out almost every day. Treating them as a smooth, continuous yield q is a fair approximation, and this is how q, the value we import, is treated when being computed.

**Sector ETFs & Stocks:** dividends come in four lumps a year, on the Monday after the third Friday of Mar/Jun/Sep/Dec, just after the quarterly option expiry. The options are American so the Black-Scholes formula should not work, however if we choose a period of time in which there are no dividend payments, for a call option, then the Black-Scholes formula can be used.

<img src="figures/bs_american.png" width="1000">

Figure shows the implied volatility being plugged into the Black-Scholes model working near perfectly, despite the option being American. This is due to choosing a call option during a time when there are no dividend payments.

---

## 15/11/2026 – Working on Heston Model

**Aims:**
- To understand what the Heston model code is doing better

**Work:**
- Got claude to simplify the code slightly

My understanding of the Quad method:

What the code is doing, is fourier transform with a negative sign in the exponent (the usual convention is to call this a forward fourier transform), on the characteristic function, to give the probability distribution function, which can be used to give a price.

The charateristic function is the FT of the pdf (or IFT depending on how you define it, it has a positive exponent). Starting from the Heston PDE, if you sub in a ansatz (inspired from the black-scholes model solution), which is a function of 2 pdfs, and sub it into the heston PDE, you get 2 PDEs for the 2 pdfs. There is a theorem (Feynman–Kac theorem) that states that the characteristic function should also obay the same PDEs. Therefore you can sub in the characteristic functions into the PDEs. Then by guessing the form of the solution, you can reduce the PDEs into ODEs, and solve for the characteristic functions. Then you need to Inverse FT the 2 characteristic functions to get the option price (or forward ft depending on ur definition, its negative exponent).

---

## 16/11/2026 – Comparing the Heston model to the Black-Scholes model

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

---

## 17/11/2026 – Random Forests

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

**MSE ($):** `[VERIFY: confirm whether RMSE ($) or MSE ($^2)]`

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

## 25/12/2026 – Full SPX 2023 accuracy & speed benchmark (with yesterday's IV vs. quote-free ML)

**Aims:**
- Compare all 9 classical and ML models on the same 2023 weekly Wednesday SPX options (calls + puts), tracking accuracy and runtime (`Train s` = fitting time, `Pred s` = pricing time).
- Test two regimes side by side:
  - **With yesterday's IV (`iv_lag`):** models see that contract's previous IV and predict how much it changes.
  - **Quote-free ML:** hides `iv_lag`, `delta_lag`, and `is_new`. Models only see contract terms plus yesterday's 1-month ATM IV and 1-day spot return — mimicking a **brand-new or illiquid option** with no old quote to copy.

**Metrics:**
- **RMSE ($):** root mean squared dollar error (heavily punishes big misses).
- **MdAE ($):** median dollar miss (typical error).
- **MAPE (%):** average percentage miss (cheap $0.50 options can blow this up).

**Work (Round 1):**
- Enabled 3 Black–Scholes baselines (`hist_vol_zm`, `vix_dec`, `lagged_iv`), Heston, RF, GBM, MLP, LSTM, and GAN in `source/error_overall_all.py` (with direct-IV support added in `source/ML_models/neural_networks/neural_nets.py`).
- Evaluated **702,009 SPX quotes across 44 Wednesdays (2023-03-01 to 2023-12-27)** using an expanding monthly walk-forward (Jan–Feb warm-up; retrained each month on earlier months only). Timings exclude downloads and cache reads. [VERIFY: record exact CPU/RAM/GPU hardware specs.]
- Saved to `source/data/benchmark_spx_2023_with_iv_lag.{csv,tex}` and `source/data/benchmark_spx_2023_quote_free.{csv,tex}`.

**Results (Round 1 — before the fairness fixes below):**

*Notes:* (1) Do **not** mix Kai's calls-only random-horizon SPX NN RMSE ($5.26 vs. $6.35 sticky-strike from `test_ml_models_spx.py`) into this weekly Wednesday calls+puts table. (2) In Round 1 only, `lagged_iv` and `heston` used **Tuesday → Wednesday** (1-day lag), while ML used **previous Wednesday → Wednesday** (1-week lag).

| Model | With `iv_lag` RMSE ($) | With `iv_lag` MdAE ($) | With `iv_lag` MAPE (%) | Quote-free RMSE ($) | Quote-free MdAE ($) | Quote-free MAPE (%) | Train s (lag / q-free) | Pred s (lag / q-free) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BS zero-mean hist vol | 35.778 | 8.767 | 40.48 | 35.778 | 8.767 | 40.48 | 0.02 / 0.01 | 0.232 / 0.235 |
| BS VIX | 27.614 | 9.173 | 56.96 | 27.614 | 9.173 | 56.96 | 0.00 / 0.00 | 0.212 / 0.210 |
| BS lagged IV (1-day lag) | 3.188 | 1.216 | 6.90 | 3.188 | 1.216 | 6.90 | 0.00 / 0.00 | 0.222 / 0.203 |
| Heston (1-day calib) | 16.171 | 2.732 | 18.11 | 16.171 | 2.732 | 18.11 | 191.25 / 191.25 | 3.944 / 4.664 |
| Random Forest | 7.141 | 2.438 | 13.31 | 12.471 | 3.077 | 21.87 | 668.48 / 277.25 | 1.472 / 1.648 |
| GBM | 7.931 | 2.387 | 14.47 | 11.853 | 2.768 | 19.55 | 45.91 / 46.36 | 3.723 / 3.928 |
| Neural Network (MLP) | 23.097 | 4.090 | 162.38 | 24.555 | 4.188 | 172.91 | 73.75 / 73.29 | 0.449 / 0.451 |
| LSTM Neural Network | 21.089 | 6.338 | 60.64 | 31.245 | 6.797 | 128.86 | 214.72 / 214.54 | 2.496 / 2.481 |
| GAN (Gen–Assessor NN) | 17.745 | 4.209 | 37.40 | 18.022 | 4.983 | 58.76 | 166.67 / 178.91 | 0.492 / 0.432 |

- **Takeaway:** Even quote-free, GBM ($11.85) and RF ($12.47) beat Heston ($16.17) and GBM trained in ~46 s (4× faster than Heston). Round 2 below fixes three fairness gaps.

---

### Upgrade (Round 2): Fair comparison + regime heatmaps

**3 fairness fixes:**
1. **Same 1-day lag:** Every model now uses **Tuesday close → Wednesday** (`cache_prev_day_chains_...pkl`).
2. **Fair NN training:** MLP, LSTM, and GAN all share a `128–128–64` SiLU backbone (`batch_size=1024`, `lr=3e-3`, up to 45 epochs) and stop early on the latest 15% of training dates (patience 7). GBM also uses 15% early stopping; RF uses `n_estimators=150, max_depth=20, min_samples_leaf=10, max_features=0.7`.
3. **Dollar-aligned (`vega²`) loss:** A 1% IV miss hurts an expensive ATM option far more than a $0.50 OTM option. Following Christoffersen & Jacobs, all 5 ML models weight training rows by clipped `vega²` (`[0.05, 20.0]`) to line up IV training with dollar RMSE.

**Work:** Re-ran both modes on the same **702,009 SPX quotes (44 Wednesdays, 2023-03-01 to 2023-12-27)** and exported moneyness × maturity grids/heatmaps to `figures/` and `source/data/benchmark_spx_2023_1day_{with_iv_lag,quote_free}.{csv,tex}` + `*_buckets.csv`. [VERIFY: record exact CPU/RAM/GPU machine specs.]

**Results (Round 2 — Tuesday close → Wednesday; `vega²`-weighted ML):**

| Model | With `iv_lag` RMSE ($) | With `iv_lag` MdAE ($) | With `iv_lag` MAPE (%) | Quote-free RMSE ($) | Quote-free MdAE ($) | Quote-free MAPE (%) | Train s (lag / q-free) | Pred s (lag / q-free) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BS zero-mean hist vol | 35.778 | 8.767 | 40.48 | 35.778 | 8.767 | 40.48 | 0.00 / 0.02 | 0.232 / 0.219 |
| BS VIX | 27.614 | 9.173 | 56.96 | 27.614 | 9.173 | 56.96 | 0.00 / 0.00 | 0.212 / 0.205 |
| BS lagged IV (1-day) | 3.188 | 1.216 | 6.90 | 3.188 | 1.216 | 6.90 | 0.00 / 0.00 | 0.210 / 0.215 |
| Heston (1-day calib) | 16.171 | 2.732 | 18.11 | 16.171 | 2.732 | 18.11 | 191.25 / 191.25 | 3.899 / 4.047 |
| Random Forest | 3.504 | 1.344 | 7.89 | 9.463 | 2.448 | 24.07 | 461.15 / 248.74 | 1.392 / 1.942 |
| GBM | 3.749 | 1.277 | 8.20 | 9.415 | 2.234 | 17.85 | 34.54 / 59.61 | 2.258 / 4.137 |
| Neural Network (MLP) | 6.431 | 1.964 | 14.16 | 15.438 | 3.732 | 58.03 | 154.87 / 183.86 | 0.685 / 0.667 |
| LSTM Neural Network | 5.934 | 2.031 | 15.82 | 14.899 | 3.199 | 26.94 | 401.61 / 439.13 | 2.885 / 2.952 |
| GAN (Gen–Assessor NN) | 6.670 | 1.896 | 14.91 | 12.563 | 2.932 | 49.33 | 340.53 / 399.66 | 0.697 / 0.695 |

*(Early-stopping epochs — with `iv_lag`: MLP mean 10.5 ep [8–26], LSTM 11.4 ep [8–29], GAN 12.1 ep [8–30]; quote-free: MLP 12.1 ep [8–19], LSTM 14.4 ep [8–27], GAN 12.4 ep [8–19].)*

<img src="figures/heatmap_winner_spx_2023_1day_with_iv_lag.png" width="1000">

<img src="figures/heatmap_winner_spx_2023_1day_quote_free.png" width="1000">

<img src="figures/heatmap_rmse_grid_spx_2023_1day_with_iv_lag.png" width="1000">

<img src="figures/heatmap_rmse_grid_spx_2023_1day_quote_free.png" width="1000">

**Key takeaways:**
- **Fairness fixes transformed ML:** With `iv_lag`, RF ($7.14 → $3.50) and GBM ($7.93 → $3.75) halved their error; the NNs improved ~3× (MLP $23.10 → $6.43, MAPE 162.4% → 14.2%; LSTM $21.09 → $5.93; GAN $17.75 → $6.67).
- **Every quote-free ML model beats Heston ($16.17):** GBM is the best all-rounder (**$9.42 RMSE**, **$2.23 MdAE**, **17.85% MAPE**, **59.6 s** train vs. 191.3 s for Heston). MLP and GAN price fastest (~0.68 s for 702k quotes, ~6× faster than Heston FFT).
- **Clear case for an adaptive selector:** Quote-free **Heston wins the calm middle** (`K/S ∈ [0.90, 1.20]`, 7–365 days), while **GBM wins the wings and short expiries** ($5–14 vs. $18–25 for Heston). With `iv_lag`, `BS-Lag` ($3.19) wins overall, though RF/GBM/Heston still beat it in 12 of 64 cells.
- *Guardrail:* Do **not** mix Kai's calls-only random-horizon SPX NN RMSE ($5.26 vs. $6.35 sticky-strike) into this table.

---

### Rough Heston vs. Standard Heston on short-dated SPX options

**Aims:** Standard Heston assumes smooth Brownian volatility (`H = 0.5`), making short-dated (<30d) implied-vol smiles too flat. Equity vol is jagged (`H ≈ 0.1`, Gatheral et al. 2018), so we test whether **Rough Heston** (`H < 0.5`) beats Standard Heston on 7–30d SPX options (with 60–90d as a control) and measure its runtime cost.

**Work (`source/classical_models/Heston/rough_heston.py` & `compare_rough_vs_heston.py`):**
- **Sped up and stabilised the solver:** Batched all 4,096 Fourier frequencies together in NumPy (minutes/hours → seconds) and switched to a stable implicit update with a high-frequency cutoff (`v_max = 400`) to prevent `NaN` blow-ups.
- **Estimated `H` with zero 2023 look-ahead:** On **2022** SPX returns (`2021-12-31` to `2022-12-30`, 252 trading days), 5-day rolling log realised vol (lags `5..30`, `q = 1`) gave **`H = 0.1197`** (`q = 2` check: **`0.0818`**; smooth GJR-GARCH vol check: **`0.4929`**, confirming `H ≈ 0.5` for smooth models).
- **Fair head-to-head test (1-day lag):** 6 evenly spaced 2023 Wednesdays (`2023-01-18`, `2023-03-22`, `2023-05-24`, `2023-08-02`, `2023-10-04`, `2023-12-13`; **30,647** quotes, `K/S ∈ [0.85, 1.15]`). Both models calibrated to the same 5 Tuesday expiries (~8–80 days) and were tested on Wednesday.

**Results (6 Wednesdays, 1-day lag, `H = 0.1197`):**

| Maturity bucket | Quotes (`N`) | Std Heston RMSE ($) | Rough Heston RMSE ($) | Dollar RMSE change | Std OTM IV RMSE (vol pts) | Rough OTM IV RMSE (vol pts) | Std MdAE ($) | Rough MdAE ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **7–15d (short)** | 9,108 | $3.77 | $4.97 | +31.7% | 3.75 | **2.53** | $1.53 | $1.99 |
| **15–30d (short)** | 15,108 | $5.04 | $7.25 | +43.8% | 2.40 | **2.33** | $3.32 | $4.06 |
| **Short (7–30d)** | 24,216 | $4.60 | $6.48 | +40.9% | 2.99 | **2.41** | $2.55 | $3.13 |
| **Control (60–90d)** | 6,431 | $8.11 | $11.18 | +37.8% | **1.15** | 1.71 | $5.48 | $6.61 |
| **All evaluated** | 30,647 | $5.53 | $7.71 | +39.5% | 2.71 | **2.28** | $2.97 | $3.85 |

**Runtime (6 dates total):** Standard Heston **4.90 s** (`0.77 s/day` calib, `2.19 ms/expiry` price) vs. Rough Heston **39.11 s** (`6.01 s/day` calib, `25.94 ms/expiry` price) — **8.0× slower overall** (`7.8×` calib, `11.8×` price).

<img src="figures/rough_vs_heston_spx_2023.png" width="1000">

**Key takeaways:**
1. **Won on smile shape:** In Panel (a) (`2023-08-02`, 14d), Rough Heston (red) captures the steep put wing and curved call wing much better than flat Standard Heston (blue). It beat Standard Heston on 7–30d OTM IV RMSE on **5 of 6 days**, cutting 7–15d IV error by **32.5%** (`3.75 → 2.53` vol pts). *(Tiny ripples near `K/S = 1.00–1.03` are just straight-line interpolation between discrete FFT grid points, spaced `≈ 0.006` apart.)*
2. **Lost on dollar RMSE because of an ATM dip:** Using one flat `v0` (instead of a full curve `xi_0(t)`) forces the optimiser to crush `v0` low whenever long-dated vol sits above short-dated vol (e.g. `0.0052` on Aug 2, `0.0029` on Dec 13). Combined with `1 / mid` calibration weights, being 3–4 vol points off right at-the-money (highest `vega`) costs more dollars than fixing the wings saves.
3. **Proof (`2023-10-04`):** On the only date with flat term structure (`v0 = 0.0357 ≈ theta = 0.0316`), Rough Heston won **every** metric: short dollar RMSE **$3.22 vs. $4.21 (−23.5%)**, control dollar RMSE **$4.44 vs. $6.04 (−26.5%)**, and control OTM IV RMSE **0.46 vs. 0.80 vol pts**.
4. **Bottom line:** Confirms rough-volatility theory on short-dated wings, but this basic constant-`v0` version is **8× slower** and needs a **forward-variance curve `xi_0(t)`** plus dollar/`vega`-aligned weights to win reliably in dollars.

---

## 26/12/2026 – Physics-Informed Neural Networks (PINNs): Pure-Physics vs. Hybrid on SPX 2023

**What a PINN is (plain English):**
A normal neural network only looks at past option prices and tries to connect the dots. A **Physics-Informed Neural Network (PINN)** also enforces the rules of option-pricing maths — the **PDE** (how price must change with spot, variance, and time to stop risk-free money), the **expiry payoff** $\max(S - K, 0)$ when time left is zero, and the **far-edge values** (a call is worth $0$ when the stock is far below the strike, and worth forward spot minus strike when far above). It checks these rules at random synthetic points ("collocation points") using PyTorch `autograd` (exact automatic derivatives).

**Essential setup (why each choice is needed):**
- **Scaled coordinates (`x = ln(S/K)`, `u = V_call / K`):** SPX is around `$4,500`, so raw $S^2 \approx 2 \times 10^7$ blows up gradients. Dividing by strike $K$ shrinks inputs and outputs to calm numbers around `0–1`. Puts come automatically from **put–call parity** ($P = C - S e^{-q\tau} + K e^{-r\tau}$), so calls and puts can never contradict each other.
- **Smooth `SiLU` layers (`128–128–64`):** Matches Round 2's MLP/LSTM/GAN size for a fair fight. We **cannot** use `ReLU` because `ReLU` is made of flat straight lines, so its second derivative (curvature) is `0` everywhere and the PDE literally disappears.
- **No fake rule at `v = 0`:** When variance hits zero, the PDE simplifies itself naturally, so we do not invent an artificial boundary condition there.

**Our 3 models & exact Tuesday → Wednesday timeline (`source/ML_models/pinn.py`, zero peeking):**
1. **Black–Scholes PINN (sanity check):** Zero market quotes. Learns purely from the Black–Scholes PDE, expiry payoff, and far edges on random `(x, tau)` points. Checked against exact `black_scholes_call` before moving to Heston.
2. **Heston Pure-Physics PINN (general solver):** Zero market quotes or dates. Trained **once** offline on random synthetic `(x, v, tau, r, q, kappa, theta, xi, rho)` points. At test time on all 44 Wednesdays, we just plug in **Tuesday close's** 5 cached Heston knobs + Wednesday's contract details (`0` retraining).
3. **Heston Hybrid PINN (quote-free market data + PDE guardrail):** Same `128–128–64` `SiLU` net, trained **from scratch** (no head start from Model 2, keeping it fair vs. MLP/LSTM/GAN) using Round 2's exact expanding monthly walk-forward (Jan–Feb warm-up, retrained 10 times for Mar–Dec on earlier months only, early-stopped on the latest 15% of training dates). Loss = past real dollar error (`lambda_data = 100`, divided by `S_ref = 4000` so numbers match scale) + physics guardrail on random synthetic points (`lambda_payoff = 10`, `lambda_bc = 1`, `lambda_pde = 0.05`).

**Key development step — why v1 failed and how v2 fixed it:**
- **v1 (Naive baseline, archived in `pinn_v1_naive_*`):** Predicted the *entire raw price* `V/K` (which shoots past `5.0` deep ITM while ATM sits around `0.01–0.05`) using uniform random points. The network focused on the huge diagonal ramp and cut a straight line right across the sharp `S = K` corner (`BS: 3.90%`, `Pure-Physics: $112.57`). Also, clipping `x = ln(S/K)` at `1.8` while leaving `S` unclipped in put–call parity created phantom errors on ultra-deep tail puts (`K < $745`), hurting Hybrid early stopping (`43/45` epochs, `2,874 s`).
- **v2 (Time-value + kink-focused):** Split price into $V/K = \text{smooth\_intrinsic}(x,\tau,r,q) + \text{envelope}\cdot w_{\text{net}}$ (exact formula using zero vol info and **unclipped** `x, tau, r, q`), so the network only learns the small, smooth bump around `S = K`. Also put 50% of random points near `S = K` and short expiries, sampled volatility ($\sqrt{v}, \sqrt{\theta}$) evenly so normal 10–25% vols aren't starved, and added a 100-step `L-BFGS` polish on Model 1.

**Results — Model 1 (Black–Scholes PINN sanity check, `K = $100`, `sigma = 0.20, r = 0.05, q = 0.015`, zero quotes):**

| Version | Rel $L_2$ error | MAPE (`C >= $0.50`) | Price RMSE | Delta MAE | Gamma MAE | Train (s) |
|---|---:|---:|---:|---:|---:|---:|
| v1 Naive (`3,000` Adam) | 3.897% | 14.10% | $0.592 | 0.04136 | 0.005290 | 111.28 |
| **v2 Time-Value (`2,500` Adam + `100` L-BFGS)** | **0.413%** | **1.35%** | **$0.063** | **0.00552** | **0.001089** | **76.95** |

<img src="figures/pinn_bs_sanity.png" width="1000">

**Results — Quote-free SPX 2023 (`702,009` quotes, 44 Wednesdays `2023-03-01` to `2023-12-27`, 1-day lag Tue → Wed):**

| Model | RMSE ($) | MdAE ($) | MAPE (%) | Train (s) | Pred (s) |
|---|---:|---:|---:|---:|---:|
| BS zero-mean hist vol | 35.778 | 8.767 | 40.48 | 0.02 | 0.219 |
| BS VIX | 27.614 | 9.173 | 56.96 | 0.00 | 0.205 |
| BS lagged IV (needs yesterday's quote) | 3.188 | 1.216 | 6.90 | 0.00 | 0.215 |
| Heston FFT (1-day calib) | 16.171 | 2.732 | 18.11 | 191.25 | 4.047 |
| Random Forest (quote-free) | 9.463 | 2.448 | 24.07 | 248.74 | 1.942 |
| GBM (quote-free) | 9.415 | 2.234 | 17.85 | 59.61 | 4.137 |
| MLP (quote-free) | 15.438 | 3.732 | 58.03 | 183.86 | 0.667 |
| LSTM (quote-free) | 14.899 | 3.199 | 26.94 | 439.13 | 2.952 |
| GAN (quote-free) | 12.563 | 2.932 | 49.33 | 399.66 | 0.695 |
| Heston PINN pure physics (v1 naive) | 112.574 | 84.616 | 2557.76 | 295.07 | 0.662 |
| Heston PINN hybrid (v1 naive) | 28.161 | 8.368 | 346.63 | 2874.47 | 0.657 |
| **Heston PINN pure physics (v2)** | **21.145** | **7.057** | **51.95** | **310.98** | **0.540** |
| **Heston PINN hybrid data + PDE (v2)** | **15.352** | **4.100** | **66.50** | **820.40** | **0.549** |

*(v2 Pure-Physics vs. Heston FFT solver gap: **$13.897 RMSE, $4.751 MdAE** across all 702,009 quotes; **$15.017 RMSE, $5.861 MdAE** inside Heston's `[0.8, 1.2] × [7–365d]` core. v2 Hybrid early-stopped at mean `28.6` epochs [range `18–35`], reaching `$12.16–$15.01` monthly test RMSE in Aug–Dec 2023. Saved to `source/data/pinn_spx_2023_1day_quote_free_overlay.{csv,tex}` and `*_buckets.csv`.)*

**Supplemental — Unquoted on Tuesday (`30,895` Wednesday quotes where `BS-Lag` is `NaN`):**

| Model | RMSE ($) | MdAE ($) | MAPE (%) |
|---|---:|---:|---:|
| Heston FFT (1-day calib) | **4.172** | **1.679** | **9.43** |
| Heston PINN pure physics (v1 → **v2**) | 114.890 → **10.062** | 100.338 → **2.839** | 3562.60 → **25.48** |
| Heston PINN hybrid (v1 → **v2**) | 20.151 → **6.459** | 5.806 → **2.249** | 347.80 → **65.63** |

<img src="figures/pinn_heston_greeks.png" width="1000">

<img src="figures/heatmap_winner_spx_2023_1day_quote_free_with_pinn.png" width="1000">

<img src="figures/heatmap_rmse_grid_spx_2023_1day_quote_free_with_pinn.png" width="1000">

**Key plain-English takeaways (viva-ready):**
- **v2 fixed everything:** BS sanity error dropped **9×** (`3.90% → 0.413%`, easily beating `< 1%`). Pure-Physics Heston dropped **5×** (`$112.57 → $21.15`, gap vs. FFT `$13.90`). Hybrid dropped to **`$15.35`** — beating **both** Heston (`$16.17`) and quote-free MLP (`$15.44`) — while running **3.5× faster** (`2,874 s → 820 s`) and pricing 702k quotes in **`0.55 s`** (**7.4× faster** than Heston FFT).
- **Why random collocation points > sparse market quotes for the PDE:** Market quotes only sit at traded strikes/expiries with gaps in between; random synthetic points cover the entire grid for free so the PDE stays smooth everywhere.
- **Why Hybrid can still price new/unquoted options:** It only learns from *earlier months'* liquid options during training and needs **no `iv_lag`** at test time — proven on the **30,895** unquoted-Tuesday quotes (`$6.46` RMSE, `$2.25` MdAE where `BS-Lag` cannot even produce a price).
- **Why quote-free instead of adding `iv_lag` (or building a `BS-Lag` residual PINN):** Tuesday's 5 Heston knobs already summarise yesterday's smile without needing each option's own old quote. Building a residual PINN on top of `BS-Lag` isn't worth doing here because: (1) it requires `iv_lag`, so it still fails on brand-new/illiquid options; (2) over a 1-day lag, `BS-Lag`'s `$3.19` miss is mostly random overnight news (even RF and GBM lose 52/64 cells to it); and (3) a different `iv_lag` per strike breaks a single-volatility PDE. *(It makes much more sense as future work over 5–20 day horizons using no-arbitrage guardrails.)*
- **Where PINNs win on the heatmap:** Across **all 11 models**, `PINN-Pure` wins **2 cells** — even beating `BS-Lag` on short-dated far-upside calls (`K/S = 1.2–1.5`, `0–7d`: `$2.63` vs. `$3.25`; `7–15d`: `$1.62` vs. `$1.72`). Excluding `BS-Lag` (10 quote-free models), PINNs win **5 of 64 cells**: `PINN-Pure` adds two long-dated near-ATM LEAPS cells (`0.95–1.00`, `180–365d`: `$11.93` vs. Heston `$12.15`; `365–730d`: `$16.12` vs. RF `$17.12`), and `PINN-Hyb` wins the big `365–730d` downside-put cell (`0.80–0.90`, `n = 4,314`, **`$11.87`** vs. GBM `$12.32` and Heston `$24.63` — cutting Heston's error in half). On downside puts (`0.5–0.9`), Hybrid gets the best of both worlds: PDE keeps short expiries calm (`$1.61–$3.53` vs. MLP `$8.00–$13.22`) while real data fixes long expiries (`$5.66–$11.87` vs. Heston `$10.55–$24.63`).
- **Why Heston still beats PINNs in the calm middle:** Every Tuesday night, Heston FFT is fitted *specifically* to the calm middle (`0.8–1.2`, `7–365d`) and solves its formula exactly — beating every quote-free ML model there too. Pure-Physics PINN only approximates that 9D formula inside a small net, while Hybrid must predict sharp dollar prices directly across *all* strikes at once (unlike Round 2's ML models, which predict smoother IV and let Black–Scholes draw the sharp curve). Hybrid trades a few dollars in the calm middle to slash Heston's wing/LEAPS errors in half — which is why Hybrid still beats Heston overall (`$15.35` vs. `$16.17`).
- **Why Heston & PINNs still matter even when `BS-Lag` (`$3.19`) or `GBM` (`$9.42`) win overall:** (1) **Smooth hedging Greeks** (`GBM`/`RF` are staircase step functions with useless derivatives, and Heston FFT finite differences spike violently to `0.0139` Gamma vs. true `0.0072` in `pinn_heston_greeks.png`, whereas PINN `autograd` gives smooth curves instantly — noting honestly that the compact 9D Heston net slightly flattens the 14d Gamma peak to `~0.0025` and its unclipped raw output dips negative for short-dated `K > S` calls before `$0` clipping); (2) **Pricing new/illiquid/OTC/exotic options** without yesterday's quote; (3) **Crash/scenario stress-testing** where spot and volatility jump together (`rho < 0`) instead of `BS-Lag`'s frozen vol.

---

## 27/12/2026 – Matched-information check: Giving all ML models & Hybrid PINN the exact same Tuesday inputs

**Why this check was needed:** In the quote-free scoreboard above, the two model families did **not** see the exact same Tuesday information:
- Quote-free ML (`RF, GBM, MLP, LSTM, GAN`) only saw **2 market-mood numbers** from Tuesday (`atm_iv_lag` = Tuesday's 1-month ATM implied vol; `spot_ret` = 1-day index return), so it could not see Tuesday's term structure or skew.
- Heston Hybrid PINN only saw Tuesday's **5 Heston knobs** (`v0, kappa, theta, xi, rho`), without `atm_iv_lag` or `spot_ret`.

**What changed (`source/ML_models/ablation_heston_features.py`):** We re-ran all quote-free models on the exact same `702,009` SPX 2023 quotes (44 Wednesdays, 10 expanding monthly retrains, zero option-specific `iv_lag`), keeping every model's Round 2 / v2 setup identical (`vega²`-weighted IV loss for ML; `128–128–64 SiLU` from scratch + PDE guardrail for `PINN-Hyb+`) and changing **only** the Tuesday market inputs:
- **`RF+, GBM+, MLP+, LSTM+, GAN+`:** base 8 quote-free features **+ Tuesday's 5 Heston knobs** (`13` features total).
- **`PINN-Hyb+`:** base 9 Heston inputs **+ `atm_iv_lag` + `spot_ret`** (`11` inputs total).
- **`GBM+Surf` (zero-calibration check):** base 8 features + 2 free Tuesday chain stats (`term_slope_lag` = 6m − 1m ATM IV, `[-0.0081, 0.0292]`; `skew_lag` = OTM put − OTM call IV, `[0.0637, 0.1210]`), needing `0 s` of Heston calibration.

**Results — Before vs. After Matched Information (`702,009` quotes; Calm Middle = `K/S ∈ [0.90, 1.20], 7–365d`, `n = 377,294`; Wings = `n = 324,715`):**

| Model (Before → **Matched-Info**) | Overall RMSE ($) | MdAE ($) | MAPE (%) | Calm Middle ($) | Wings ($) | Unquoted Tue (`30,895`) RMSE / MdAE ($) | Cell Wins (`/64`) | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Heston FFT (1-day calib) | 16.171 | 2.732 | 18.11 | **5.521** | 23.020 | **4.172** / 1.679 | 33 → **32** | 191.25 |
| `GBM+Surf` (free Tue slope/skew, `0 s` calib) | 9.631 | 2.255 | 17.76 | 8.698 | 10.614 | 4.807 / 1.386 | — | 116.70 |
| `RF` → **`RF+` (+5 Heston knobs)** | 9.463 → **8.967** | 2.382 | 27.03 | 8.568 | **9.410** | 5.546 / 1.359 | 3 → **9** | 320.02 |
| `GBM` → **`GBM+` (+5 Heston knobs)** | 9.415 → **9.125** | **2.202** | **16.74** | 8.490 | 9.811 | 4.519 / **1.327** | 22 → **12** | 61.18 |
| `MLP` → **`MLP+` (+5 Heston knobs)** | 15.438 → 16.267 | 3.159 | 42.35 | 16.516 | 15.973 | 9.997 / 1.813 | 1 → 0 | 246.31 |
| `LSTM` → **`LSTM+` (+5 Heston knobs)** | 14.899 → **11.008** | 2.917 | 29.21 | 9.798 | 12.264 | 5.405 / 1.715 | 0 → 0 | 1220.21 |
| `GAN` → **`GAN+` (+5 Heston knobs)** | 12.563 → 16.186 | 3.810 | 83.14 | 15.438 | 17.013 | 12.865 / 1.830 | 0 → 1 | 527.31 |
| `PINN-Pure` (unchanged, zero quotes) | 21.145 | 7.057 | 51.95 | — | — | 10.062 / 2.839 | 4 → **3** | 310.98 |
| `PINN-Hyb` → **`PINN-Hyb+` (+`atm_iv`, `ret`)** | 15.352 → **14.244** | 3.585 | 64.89 | **8.772** | 18.687 | 5.699 / 2.165 | 1 → **7** | 1975.62 |

*(Early-stopping epochs across the 10 retrains: `MLP+` mean `15.5` [8–29], `LSTM+` `12.0` [8–21], `GAN+` `15.7` [8–45], `PINN-Hyb+` `28.0` [14–35], reaching `$11.80` monthly RMSE in Nov 2023. Saved to `source/data/ablation_heston_features_spx_2023.{csv,tex}`, `*_buckets.csv`, and `ablation_heston_features_unquoted_tuesday.csv`.)*

<img src="figures/heatmap_ablation_heston_features_spx_2023.png" width="1000">

<img src="figures/heatmap_ablation_rmse_grid_spx_2023.png" width="1000">

**Key plain-English takeaways:**
- **Heston still dominates the calm middle (`33 → 32` cells, `$5.52` vs. `$8.49+`):** Giving ML the exact same 5 Tuesday Heston knobs did **not** let trees or nets take Heston's core. Why? Heston FFT plugs those 5 knobs straight into an exact pricing equation, whereas ML only sees ~8–44 unique historical Tuesdays across 2023 (all ~16k quotes on a single day share identical knobs) — too few unique days to learn an exact 9D physics formula from scratch.
- **Trees set new quote-free records & `LSTM+` surges:** `RF+` hits **`$8.97`** RMSE (first quote-free model under `$9`), `GBM+` hits **`$9.13`** with the best quote-free MdAE (**`$2.20`**) and MAPE (**`16.74%`**, beating Heston's `18.11%`) plus the lowest median error on brand-new unquoted contracts (**`$1.33`**), and **`LSTM+` drops 26% (`$14.90 → $11.01`)** to become #1 neural network because its 5-week rolling window smooths single-day calibration jitter. Raw 2-point `GBM+Surf` (`$9.63`) slightly trailed base `GBM` (`$9.42`), showing Heston's 5 structural knobs carry cleaner information than noisy 2-point IV differences.
- **Controlled proof that the PDE guardrail prevents overfitting (`PINN-Hyb+` vs. `MLP+` & `GAN+`):** On the **exact same `128–128–64 SiLU` network and exact same Tuesday inputs**, unconstrained `MLP+` (`$15.44 → $16.27`, middle `$16.52`) and `GAN+` (`$12.56 → $16.19`, middle `$15.44`) got *worse* — with only ~8–44 unique historical Tuesdays, they memorised noisy daily knob quirks and failed on unseen Wednesdays. By contrast, **`PINN-Hyb+` improved (`$15.35 → $14.24`, middle `$8.77`)** — nearly **2× more accurate than `MLP+` in the calm middle** and on brand-new unquoted contracts (`$5.70` vs. `$10.00`) — proving the Heston PDE residual forces physically smooth behaviour and stops date-level overfitting.
- **Clean 4-zone quote-free heatmap (`PINN-Hyb+` captures a 7-cell LEAPS block):** Giving `PINN-Hyb+` `atm_iv_lag` and `spot_ret` doubled PINN wins from `5` to **`10` of `64` cells**, sweeping an entire **7-cell gold block of long-dated LEAPS (`180–730d`, `K/S = 0.80–1.05`, `35,432` quotes)** at `$7.41–$16.02` (beating Heston `$12.15–$24.75` and `MLP+` `$14.20–$34.98`). *Why?* Heston's 5 knobs are fitted mostly to shorter expiries so its curve drifts by 1–2 years, while trees get jagged where long-dated quotes are sparser; `PINN-Hyb+` blends smooth physics extrapolation with real past LEAPS quotes. The quote-free map now divides cleanly into 4 specialist zones — an ideal setup for Chapter 7's adaptive selector: **(1) Calm middle → Heston (32 cells); (2) Short/medium downside skew & `0–7d` → `GBM+` (12) & `RF+` (9); (3) Long-dated LEAPS (`180–730d`) → `PINN-Hyb+` (7); (4) Short-dated far-upside calls → `PINN-Pure` (3) & `GAN+` (1).**

---

## 28/12/2026 – SPX 2023 Time-Series Comparison (Weekly RMSE vs. VIX & Single-Option Paths)

**Work:** Built `source/ML_models/spx_2023_time_series.py` (100% offline using existing 2023 caches + saved `pinn_heston_pure.pt`; exact matched-info overall RMSEs reproduced bit-for-bit: `RF+ $8.967`, `GBM+ $9.125`, `PINN-Hyb+ $14.244`, `Heston $16.171`, `PINN-Pure $21.145`, `BS-VIX $27.614`, `BS-Lag $3.188`). Saved per-Wednesday errors to `source/data/spx_2023_weekly_rmse_timeseries.csv`.

<img src="figures/spx_2023_weekly_rmse_timeseries.png" width="1000">

<img src="figures/spx_2023_option_lifetime_timeseries.png" width="1000">

**Key plain-English takeaways:**
- **June 2023 regime-shift proof (why trees need physics backup!):** When VIX suddenly fell into an unseen low-vol regime in June 2023 (`17.5% → 13.7%`), trees (`GBM+`, `RF+`) could not extrapolate outside Jan–May's training range and spiked to **`$21.90` / `$20.46` overall** (and **`$37.61` / `$37.43` on LEAPS** on June 28). Meanwhile **`PINN-Hyb+` stayed calm (`$13.89` June monthly RMSE; `$10.76–$11.37` on LEAPS)** because its Heston PDE extrapolates smoothly into unseen volatility levels. Once June entered the training pool in July, `GBM+` snapped right back to `$4–$8`.
- **March 15 SVB shock (`VIX = 23.7%`):** Every model spiked together when volatility jumped overnight (`Heston $24.69`, `PINN-Hyb+ $26.67`, `GBM+ $19.39`, even `BS-Lag $7.68`), showing why volatility regime matters for the adaptive selector.
- **Consistent LEAPS win & single-option paths:** From Aug–Dec 2023, `PINN-Hyb+` stays steadily below Heston week after week (`$5.38–$9.20` vs. `$11.17–$22.28` in Panel b). On the two individual 44-week SPX contracts, `PINN-Hyb+` wins the near-ATM Dec-2023 call (`K = $4,025`: **`$5.80`** vs. `GBM+ $8.59`, `Heston $9.18`), while the Dec-2024 LEAPS downside put (`K = $3,500`) visually exposes Heston's systematic **`−$20` to `−$55` underpricing** (`$27.91` RMSE) compared to `GBM+` (`$10.19`) and `PINN-Hyb+` (`$14.10`).

---

## 28/12/2026 – Cross-Sector 2023 Benchmark (11 SPDR Sector ETFs + SPX)

**Aims & setup (`source/ML_models/sector_benchmark_2023.py`):** Test whether model rankings change across different US market sectors — motivating a **sector-aware Adaptive Selector**. All **11 SPDR Sector ETFs** (`XLB`–`XLY`) were run separately on 2023 weekly Wednesdays (1-day lag Tue → Wed, 10 expanding monthly retrains Mar–Dec, strict matched-info quote-free inputs: ID + Tuesday's 2 mood stats + Tuesday's 5 Heston knobs, zero `iv_lag`; `PINN-Hyb+` scales its data loss by each ETF's median share price instead of SPX's `$4,000`), with **SPX** appended from the verified matched-info benchmark. Because ETF options are American with quarterly lump dividends, we kept only dividend-free contracts (`q = 0`), leaving `40` clean test weeks per ETF (`~4` Tuesdays immediately before Mar/Jun/Sep/Dec ex-dividend dates have no `>= 7d` dividend-free options left and are cleanly skipped by Heston). To compare cheap (`XLF ~$33`) and expensive (`XLK ~$166`, `SPX ~$4,326`) tickers fairly, RMSE is normalised to **basis points of spot** (`10,000 × RMSE / mean_Spot`, where `100 bps = 1%` of share price), and the heatmap colour / dot plot show **ratio vs. Heston** (`< 1.0` beats Heston).

**Results — Normalised RMSE in bps of spot (sorted calm → volatile; bold = best quote-free model; saved in `source/data/sector_benchmark_2023_{rmse,bps}.csv` & `*_summary.tex`):**

| Sector (Med IV, `N`) | BS-Hist | BS-VIX | Heston | `RF+` | `GBM+` | `MLP+` | `LSTM+` | `GAN+` | `PINN-Pure` | `PINN-Hyb+` | `BS-Lag` | Quote-Free Winner |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `XLV` Health Care (`17.1%`, `16,512`) | 29.9 | 30.0 | 21.1 | **17.1** | 18.1 | 87.9 | 87.0 | 86.7 | 30.3 | 68.1 | 16.0 | **`RF+`** (`$0.225`) |
| `XLP` Cons. Staples (`17.4%`, `10,491`) | 30.7 | 35.7 | 25.4 | **22.5** | 23.1 | 102.4 | 102.1 | 105.4 | 34.6 | 93.4 | 20.2 | **`RF+`** (`$0.164`) |
| `XLI` Industrials (`20.1%`, `14,636`) | 31.8 | 24.6 | 20.5 | **18.0** | 18.8 | 52.9 | 45.1 | 27.1 | 24.6 | 78.3 | 15.0 | **`RF+`** (`$0.186`) |
| `XLB` Materials (`20.7%`, `11,040`) | 34.5 | 31.4 | 24.4 | 22.5 | **21.6** | 119.5 | 37.7 | 84.7 | 29.6 | 89.1 | 18.4 | **`GBM+`** (`$0.173`) |
| `XLU` Utilities (`21.1%`, `10,838`) | 34.0 | 33.4 | 28.3 | **25.5** | 27.4 | 113.6 | 106.1 | 105.6 | 30.0 | 76.8 | 22.0 | **`RF+`** (`$0.165`) |
| `XLC` Comm. Svcs (`23.7%`, `10,285`) | 40.8 | 45.5 | 28.0 | **27.1** | 27.5 | 64.3 | 73.5 | 90.0 | 30.2 | 90.9 | 22.0 | **`RF+`** (`$0.174`) |
| `XLK` Technology (`25.1%`, `21,520`) | 29.4 | 36.6 | 18.9 | 18.6 | **18.4** | 100.0 | 37.5 | 75.9 | 20.3 | 53.4 | 14.5 | **`GBM+`** (`$0.305`) |
| `XLY` Cons. Discret. (`25.8%`, `21,976`) | 32.0 | 45.6 | 20.0 | 20.5 | **19.8** | 80.5 | 53.4 | 45.3 | 20.6 | 68.3 | 15.2 | **`GBM+`** (`$0.317`) |
| `XLF` Financials (`26.3%`, `8,073`) | 35.2 | 32.5 | 25.5 | 23.0 | **22.3** | 102.3 | 98.8 | 101.7 | 27.3 | 93.2 | 16.5 | **`GBM+`** (`$0.075`) |
| `XLRE` Real Estate (`26.6%`, `1,313`) | 43.3 | 49.1 | 30.9 | 28.5 | **27.3** | 39.6 | 50.8 | 44.4 | 34.0 | 111.0 | 22.7 | **`GBM+`** (`$0.100`) |
| `XLE` Energy (`27.4%`, `17,955`) | 30.2 | 55.4 | **15.9** | 18.2 | 19.9 | 91.4 | 92.0 | 55.5 | 17.3 | 71.6 | 16.0 | **`Heston`** (`$0.134`) |
| `SPX` S&P 500 (`16.2%`, `702,009`) | 82.7 | 63.8 | 37.4 | **20.7** | 21.1 | 37.6 | 25.4 | 37.4 | 48.9 | 32.9 | 7.4 | **`RF+`** (`$8.97`) |

<img src="figures/heatmap_sector_vs_model_2023.png" width="1000">

<img src="figures/dotplot_sector_relative_rmse_2023.png" width="1000">

**Key plain-English takeaways (motivating a sector-aware Adaptive Selector):**
- **Clean calm-to-volatile sector staircase:** Sorting sectors by typical implied vol splits winners cleanly: **calm/defensive sectors (`17–24%` IV: `XLV, XLP, XLI, XLU, XLC`, plus `SPX`) favour `RF+`** (5 of 6 ETFs), **higher-vol cyclical/tech/rate sectors (`21–27%` IV: `XLB, XLK, XLY, XLF, XLRE`) favour `GBM+`** (5 of 6), and the **most volatile commodity sector (`XLE` Energy, `27.4%` IV) favours stochastic-volatility physics — `Heston` (`15.9 bps`) even beats `BS-Lag` (`16.0 bps`)!**
- **Zero-shot transfer triumph for `PINN-Pure`:** Trained **once** on synthetic numbers with **zero** ETF training quotes, `PINN-Pure` (`17.3–34.6 bps`) closely shadows `Heston FFT` across **every single sector** (`XLE 17.3`, `XLK 20.3`, `XLY 20.6` bps) — beating every data-trained neural net on all 11 ETFs, and even beating **`RF+` (`18.2`) and `GBM+` (`19.9`) on Energy (`XLE`)**!
- **Why data-trained neural nets (`MLP+`, `LSTM+`, `GAN+`, `PINN-Hyb+`) failed on small ETFs (`40–111 bps`) while thriving on `SPX` (`25–38 bps`):** **Data starvation!** Our `128–128–64` network (`~27k` weights) has `702,009` quotes on SPX, but only `1,313–21,976` total quotes per ETF (just `312–5,173` rows in March!). Training a big neural net separately from scratch per thin ETF either overfits tiny validation splits (`MLP+/LSTM+/GAN+`) or gets too few gradient steps (`PINN-Hyb+`). By contrast, **trees (`RF+/GBM+`)** and **physics models (`Heston`, zero-shot `PINN-Pure`)** stay rock-solid even on thin markets like `XLRE` (`1,313` quotes). *(Future fix: pool all 11 ETFs into one cross-sector NN or warm-start `PINN-Hyb+` from `PINN-Pure`.)*
- **Why `BS-VIX` fails on high-vol sectors & why Heston is closer on ETFs than SPX:** S&P 500 `VIX (~16%)` badly underestimates sector vol on Energy (`55.4 bps`), Real Estate (`49.1 bps`), and Discretionary (`45.6 bps`). Meanwhile, Heston is much tighter on ETFs (`15.9–30.9 bps`) than SPX (`37.4 bps`) because the ETF dividend-free filter keeps mostly `< 90d` contracts (Heston's sweet spot) and drops the `1–2`-year LEAPS where SPX Heston drifts.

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
