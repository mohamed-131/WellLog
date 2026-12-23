from dlisio import dlis
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

datasets = []

with dlis.load("WESTMEREENIE18SBT.DLS") as files:
    for f in files:
        for frame in f.frames:
            curves = frame.curves()

            df = pd.DataFrame({
                "DEPTH": curves["DEPTH"],
                "GR": curves["GR"],
                "CCL": curves["CCL"]
            })

            datasets.append(df)

reference = datasets[0]
repeat = datasets[1]

#clean the data from crazy negatives and nans
reference = reference.replace(-999.25, np.nan)
repeat = repeat.replace(-999.25, np.nan)
reference = reference.dropna(subset=['DEPTH'])
repeat = repeat.dropna(subset=['DEPTH'])

reference = reference.reset_index(drop=True)
repeat = repeat.reset_index(drop=True)


min_depth1 = reference['DEPTH'].min()
max_depth1 = reference['DEPTH'].max()

min_depth2 = repeat['DEPTH'].min()
max_depth2 = repeat['DEPTH'].max()

print(min_depth1, max_depth1)
print(min_depth2, max_depth2)

# Sampling interval
ref = reference['DEPTH'].diff()
rep = repeat['DEPTH'].diff()

print(ref.mean())
print(rep.mean())

print(ref.min(), ref.max())
print(rep.min(), rep.max())

# Monotonicity
print(reference['DEPTH'].is_monotonic_increasing)
print(repeat['DEPTH'].is_monotonic_increasing)

# Duplicate depths
print(reference['DEPTH'].duplicated().sum())
print(repeat['DEPTH'].duplicated().sum())

# Missing values
print(reference.isna().sum())
print(repeat.isna().sum())

print(reference.min())
print(repeat.min())
print((reference == -999).sum())
print((repeat == -999).sum())


#find out the overlapping range: 

start_depth = max(min_depth1, min_depth2)
finish_depth = min(max_depth1, max_depth2)

if(finish_depth > start_depth): 
    ref = reference[reference['DEPTH'].between(start_depth, finish_depth)]
    rep = repeat[repeat['DEPTH'].between(start_depth, finish_depth)]
else: 
    print("finish depth is less than start depth")  
ref = ref.reset_index(drop=True)
rep = rep.reset_index(drop=True)


# Gamma Ray plot
plt.figure(figsize=(14, 5))

plt.plot(ref['DEPTH'], ref['GR'], label='Reference')
plt.plot(rep['DEPTH'], rep['GR'], label='Repeat')

plt.xlabel('Depth (m)')
plt.ylabel('Gamma Ray (gAPI)')
plt.title('Gamma Ray Comparison')
plt.legend()
plt.grid()

# CCL plot
plt.figure(figsize=(14, 5))

plt.plot(ref['DEPTH'], ref['CCL'], label='Reference')
plt.plot(rep['DEPTH'], rep['CCL'], label='Repeat')

plt.xlabel('Depth (m)')
plt.ylabel('CCL (mV)')
plt.title('CCL Comparison')
plt.legend()
plt.grid()

plt.show()




#PEAK DETECTION + removing duplicates

threshhold = 100
ref_peaks = []
rep_peaks = []

for i in range(1, len(ref['CCL']) - 1):
    prev = ref['CCL'].iloc[i - 1]
    nextt = ref['CCL'].iloc[i + 1]
    current = ref['CCL'].iloc[i]
    depth = ref['DEPTH'].iloc[i]

    if(current > threshhold and current > prev and current > nextt):
        if not ref_peaks or depth - ref_peaks[-1][0] >= 0.5:
            ref_peaks.append((depth, current))
        else:
            if current > ref_peaks[-1][1]:
                ref_peaks[-1] = (depth, current)

print(ref_peaks)


for i in range(1, len(rep['CCL']) - 1):
    pr = rep['CCL'].iloc[i - 1]
    ne = rep['CCL'].iloc[i + 1]
    cu = rep['CCL'].iloc[i]
    depth = rep['DEPTH'].iloc[i]

    if(cu > threshhold and cu > pr and cu > ne):
        if not rep_peaks or depth - rep_peaks[-1][0] >= 0.5:
            rep_peaks.append((depth, cu))
        else:
            if cu > rep_peaks[-1][1]:
                rep_peaks[-1] = (depth, cu)

print(rep_peaks)




#Collar matching and depth correction


corrections = []
# use d = drefrence - drepeat


corrections = []

for i in range(0, min(len(ref_peaks), len(rep_peaks))):
    d = ref_peaks[i][0] - rep_peaks[i][0]
    corrections.append(d)

print("corrections: ", corrections)


#GLOBAL depth CORRECTIONS
#use median less sensitive to outliers

median = np.median(corrections)

# create new column in REP and add median to og depth
rep['DEPTH_GLOBAL'] = rep['DEPTH'] + median


#inear Regression correction
#ynew - yold = mx + b
#ynew = yold + (mx + b)
#x is repeat depth, y is correction

X = []

for peak in rep_peaks:
    X.append(peak[0])

Y = corrections

m, b = np.polyfit(X, Y, 1)

#m is slope, b is y int

rep["DEPTH_LINEAR"] = rep["DEPTH"] + (m *(rep["DEPTH"]) + b)


#LINEAR INTERPOLATION method 3

rep['DEPTH_LOCAL'] = rep['DEPTH'] + np.interp(rep['DEPTH'], X, Y)

#Leave-One-Out Cross-Validation (LOOCV) fit each model using seven collars and test it on the remaining collar, repeating this eight times.

xnew = np.array(X)
ynew = np.array(Y)
errors = []
linear_errors = []
local_errors = []
baseline_errors = []

for i in range(len(xnew)):
    x_train = np.delete(xnew, i)
    y_train = np.delete(ynew, i)

    x_test = xnew[i]
    y_test = ynew[i]

    # Global correction
    medy = np.median(y_train) - y_test
    errors.append(medy)

    # Linear correction
    z, v = np.polyfit(x_train, y_train, 1)
    prediction = z * x_test + v
    error = prediction - y_test
    linear_errors.append(error)

    # Local correction
    predict = np.interp(x_test, x_train, y_train) - y_test
    local_errors.append(predict)

    # Baseline (no correction)
    baseline_errors.append(0 - y_test)
    
    
#RMSE normal

total = 0
for i in range(len(errors)): 
    val = errors[i] ** 2
    total += val

mean = total / len(errors)
rmse = np.sqrt(mean)


#RMSE linear error

total1 = 0
for i in range(len(linear_errors)): 
    val1 = linear_errors[i] ** 2
    total1 += val1

mean1 = total1 / len(linear_errors)
rmse1 = np.sqrt(mean1)


#local interpolation validation

total2 = 0
for i in range(len(local_errors)): 
    val2 = local_errors[i] ** 2
    total2 += val2

mean2 = total2 / len(local_errors)
rmse2 = np.sqrt(mean2)

#baseline interploation validation 

total3 = 0
for i in range(len(baseline_errors)):
    val3 = baseline_errors[i] ** 2
    total3 += val3

mean3 = total3 / len(baseline_errors)
rmse3 = np.sqrt(mean3)


print("Baseline RMSE:", rmse3)
print("Global RMSE:", rmse)
print("Linear RMSE:", rmse1)
print("Local RMSE:", rmse2)



#Gamma ray Validation Pearson correlation coefficient measures correlation between 2 things
#depth correction models actually improve the alignment of the entire well log, rather than just the casing collars.
# GAMMA RAY VALIDATION

ref_gr = ref.dropna(subset=['GR'])
rep_gr = rep.dropna(subset=['GR'])


# Check corrected depths

print((np.diff(rep_gr['DEPTH_GLOBAL']) > 0).all())
print((np.diff(rep_gr['DEPTH_LINEAR']) > 0).all())
print((np.diff(rep_gr['DEPTH_LOCAL']) > 0).all())


# Find common depth range

start = max(
    ref_gr['DEPTH'].min(),
    rep_gr['DEPTH'].min(),
    rep_gr['DEPTH_GLOBAL'].min(),
    rep_gr['DEPTH_LINEAR'].min(),
    rep_gr['DEPTH_LOCAL'].min()
)

end = min(
    ref_gr['DEPTH'].max(),
    rep_gr['DEPTH'].max(),
    rep_gr['DEPTH_GLOBAL'].max(),
    rep_gr['DEPTH_LINEAR'].max(),
    rep_gr['DEPTH_LOCAL'].max()
)

ref_gr = ref_gr[ref_gr['DEPTH'].between(start, end)]


# Interpolate gamma ray

gr_baseline = np.interp(
    ref_gr['DEPTH'],
    rep_gr['DEPTH'],
    rep_gr['GR']
)

gr_global = np.interp(
    ref_gr['DEPTH'],
    rep_gr['DEPTH_GLOBAL'],
    rep_gr['GR']
)

gr_linear = np.interp(
    ref_gr['DEPTH'],
    rep_gr['DEPTH_LINEAR'],
    rep_gr['GR']
)

gr_local = np.interp(
    ref_gr['DEPTH'],
    rep_gr['DEPTH_LOCAL'],
    rep_gr['GR']
)


# Exclude large gaps in repeat measurements

valid = np.ones(len(ref_gr), dtype=bool)

for column in ['DEPTH', 'DEPTH_GLOBAL', 'DEPTH_LINEAR', 'DEPTH_LOCAL']:

    depths = rep_gr[column].to_numpy()

    for i in range(len(depths) - 1):

        gap = depths[i + 1] - depths[i]

        if gap > 0.16:

            inside_gap = (
                (ref_gr['DEPTH'] > depths[i]) &
                (ref_gr['DEPTH'] < depths[i + 1])
            )

            valid = valid & ~inside_gap.to_numpy()


# Pearson correlation

actual_gr = ref_gr['GR'].to_numpy()

corr_baseline = np.corrcoef(actual_gr[valid], gr_baseline[valid])[0, 1]

corr_global = np.corrcoef(actual_gr[valid], gr_global[valid])[0, 1]

corr_linear = np.corrcoef(actual_gr[valid], gr_linear[valid])[0, 1]

corr_local = np.corrcoef(actual_gr[valid], gr_local[valid])[0, 1]


# Results

print("Valid GR measurements:", valid.sum())

print("Baseline GR correlation:", corr_baseline)
print("Global GR correlation:", corr_global)
print("Linear GR correlation:", corr_linear)
print("Local GR correlation:", corr_local)


#QUALITY CONTROL
#flag suspicious collars already in local_errors
#using 0.1524 as thershhold cause its 2 x 0.0762 the depth sampling interval
# AUTOMATED QUALITY CONTROL

qc_threshold = 0.1524
flagged = 0

for i in range(len(local_errors)):

    error = abs(local_errors[i])

    if error > qc_threshold:

        print("Collar:", i + 1)
        print("Depth:", X[i], "m")
        print("Prediction error:", error, "m")
        print("QC FLAG: Manual review required")
        print("-------------------------")

        flagged += 1

print("Total collars:", len(local_errors))
print("Flagged collars:", flagged)
print("Passed collars:", len(local_errors) - flagged)

# FINAL VISUALIZATION

plt.figure(figsize=(14, 5))

plt.plot(ref['DEPTH'], ref['CCL'], label='Reference')
plt.plot(rep['DEPTH'], rep['CCL'], label='Original', alpha=0.5)
plt.plot(rep['DEPTH_LOCAL'], rep['CCL'], label='Corrected')

plt.xlabel('Depth (m)')
plt.ylabel('CCL (mV)')
plt.title('CCL Alignment Before and After Correction')
plt.legend()
plt.grid()
plt.tight_layout()


# GAMMA RAY COMPARISON

plt.figure(figsize=(14, 5))

plt.plot(ref['DEPTH'], ref['GR'], label='Reference')
plt.plot(rep['DEPTH'], rep['GR'], label='Original', alpha=0.5)
plt.plot(rep['DEPTH_LINEAR'], rep['GR'], label='Corrected')

plt.xlabel('Depth (m)')
plt.ylabel('Gamma Ray (gAPI)')
plt.title('Gamma Ray Alignment Before and After Correction')
plt.legend()
plt.grid()
plt.tight_layout()


# RMSE COMPARISON

plt.figure(figsize=(8, 5))

plt.bar(
    ['Baseline', 'Global', 'Linear', 'Local'],
    [rmse3 * 100, rmse * 100, rmse1 * 100, rmse2 * 100]
)

plt.ylabel('RMSE (cm)')
plt.title('Correction Model Performance')
plt.tight_layout()

plt.xlim(997, 1005)
plt.show()