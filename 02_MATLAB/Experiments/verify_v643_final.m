
%% V6.4.3 FINAL NUMERICAL VERIFICATION
% Adaptive Coordinate Descent FPGA Accelerator
% Preserves V6.3-B and V6.4 detector implementations.
% Uses original A1 regression cases.

clear;
clc;
close all;

%% 1. Project setup

root = 'C:\Users\harsh\Music\Adaptive_CD_FPGA';

cd(root);

addpath(genpath(fullfile(root,'02_MATLAB')));

inputFile = fullfile(root, ...
    '06_Results','MATLAB','Audit', ...
    'A1_20261218_171934086', ...
    'audit_v2_computation.mat');

assert(isfile(inputFile), ...
    'Original A1 experiment not found.');

A = load(inputFile);

assert(isfield(A,'cases'));
assert(isfield(A,'S'));
assert(isfield(A,'sigma_sqr'));
assert(isfield(A,'threshold'));

cases = A.cases;
S = A.S;
sigma_sqr = A.sigma_sqr;
threshold = A.threshold;

T = numel(cases);

assert(T == 5, ...
    'Expected five original A1 cases.');

assert(~isempty(which('cd_adaptive_v63')));
assert(~isempty(which('cd_adaptive_v64')));

fprintf('[PASS] Original A1 cases loaded.\n');

fprintf('V6.3 detector: %s\n', ...
    which('cd_adaptive_v63'));

fprintf('V6.4 detector: %s\n', ...
    which('cd_adaptive_v64'));

%% 2. Verification configuration

tauD = 1e-5;
stabilityTolerance = 1e-6;
estimateTolerance = 1e-6;

algorithm = ["V6.3-B"; "V6.4"];

fprintf('\n====================================\n');
fprintf('V6.4.3 FINAL NUMERICAL VERIFICATION\n');
fprintf('====================================\n');

fprintf('Detection threshold: %.12e\n',threshold);
fprintf('Recovery threshold: %.12e\n',tauD);
fprintf('Stability tolerance: %.12e\n', ...
    stabilityTolerance);

%% 3. Allocate result arrays

TP = zeros(T,2);
TN = zeros(T,2);
FP = zeros(T,2);
FN = zeros(T,2);

inverseError = nan(T,2);
residualError = nan(T,2);
hermitianError = nan(T,2);
conditionNumber = nan(T,2);
minimumEigenvalue = nan(T,2);

peakActivity = nan(T,2);
peakInverseError = nan(T,2);

recoveryResidual = nan(T,2);
recoveryCount = zeros(T,2);
recoveryFailures = zeros(T,2);

choleskyFailures = zeros(T,2);
inverseCholeskyFailures = zeros(T,2);

coordinateVisits = zeros(T,2);
covarianceUpdates = zeros(T,2);
recursiveUpdates = zeros(T,2);
rootCalls = zeros(T,2);
sweeps = zeros(T,2);
checkedSweeps = zeros(T,2);

runtime = zeros(T,2);

estimateDifference = zeros(T,1);
classificationDifference = zeros(T,1);

estimates = cell(T,2);
predictions = cell(T,2);
statistics = cell(T,2);
diagnostics = cell(T,2);

%% 4. Paired regression experiments

for t = 1:T

    c = cases{t};

    truth = logical(c.truth(:));

    for a = 1:2

        % Same solver seed for both algorithms.
        rng(c.solverSeed);

        timer = tic;

        if a == 1

            [x,st,dg] = cd_adaptive_v63( ...
                sigma_sqr,c.Beta,c.Y,S,tauD);

        else

            [x,st,dg] = cd_adaptive_v64( ...
                sigma_sqr,c.Beta,c.Y,S,tauD);

        end

        runtime(t,a) = toc(timer);

        % IMPORTANT:
        % Both detectors already return normalized activity.
        % Do not multiply by maxBeta again.

        x = x(:);

        assert(numel(x)==numel(truth));
        assert(isreal(x));
        assert(all(isfinite(x)));
        assert(all(x>=0));

        detected = x >= threshold;

        estimates{t,a} = x;
        predictions{t,a} = detected;
        statistics{t,a} = st;
        diagnostics{t,a} = dg;

        %% Detection metrics

        TP(t,a) = sum(detected & truth);
        TN(t,a) = sum(~detected & ~truth);
        FP(t,a) = sum(detected & ~truth);
        FN(t,a) = sum(~detected & truth);

        %% Correct diagnostic extraction

        assert(isfield(dg,'checked'));

        checked = logical(dg.checked(:));

        assert(any(checked), ...
            'No evaluated diagnostic sweeps.');

        checkedSweeps(t,a) = nnz(checked);

        inverseError(t,a) = checkedMetric( ...
            dg,'inverseError',checked,'max');

        residualError(t,a) = checkedMetric( ...
            dg,'residualError',checked,'max');

        hermitianError(t,a) = checkedMetric( ...
            dg,'hermitianError',checked,'max');

        conditionNumber(t,a) = checkedMetric( ...
            dg,'conditionNumber',checked,'max');

        minimumEigenvalue(t,a) = checkedMetric( ...
            dg,'minEigenvalue',checked,'min');

        choleskyFailures(t,a) = checkedMetric( ...
            dg,'choleskyFailure',checked,'sum');

        inverseCholeskyFailures(t,a) = checkedMetric( ...
            dg,'inverseCholeskyFailure',checked,'sum');

        peakActivity(t,a) = dg.peakEstimate;
        peakInverseError(t,a) = dg.peakInverseError;

        %% Workload statistics

        coordinateVisits(t,a) = st.coordinateVisits;
        covarianceUpdates(t,a) = st.covarianceUpdates;
        recursiveUpdates(t,a) = st.recursiveUpdates;
        rootCalls(t,a) = st.rootCalls;
        sweeps(t,a) = st.sweeps;

        %% Recovery statistics

        recoveryCount(t,a) = st.recoveryCount;

        recoveryFailures(t,a) = ...
            st.recoveryCholeskyFailures;

        if st.recoveryCount > 0

            rr = st.recoveryResidual;

            assert(~isempty(rr));
            assert(isreal(rr));
            assert(all(isfinite(rr(:))));
            assert(all(rr(:)>=0));

            recoveryResidual(t,a) = max(rr(:));

        end

    end

    %% Paired estimate agreement

    estimateDifference(t) = max(abs( ...
        estimates{t,1}-estimates{t,2}));

    classificationDifference(t) = nnz( ...
        predictions{t,1}~=predictions{t,2});

    fprintf('\nTrial %d/%d completed.\n',t,T);

    fprintf('V6.3 TP=%d TN=%d FP=%d FN=%d\n', ...
        TP(t,1),TN(t,1),FP(t,1),FN(t,1));

    fprintf('V6.4 TP=%d TN=%d FP=%d FN=%d\n', ...
        TP(t,2),TN(t,2),FP(t,2),FN(t,2));

    fprintf('Inverse error: %.6e -> %.6e\n', ...
        inverseError(t,1),inverseError(t,2));

    fprintf('Residual error: %.6e -> %.6e\n', ...
        residualError(t,1),residualError(t,2));

    fprintf('Hermitian error: %.6e -> %.6e\n', ...
        hermitianError(t,1),hermitianError(t,2));

    fprintf('Recovery operations: %d -> %d\n', ...
        recoveryCount(t,1),recoveryCount(t,2));

    fprintf('Coordinate visits: %d -> %d\n', ...
        coordinateVisits(t,1),coordinateVisits(t,2));

    fprintf('Covariance updates: %d -> %d\n', ...
        covarianceUpdates(t,1),covarianceUpdates(t,2));

    fprintf('Maximum estimate difference: %.6e\n', ...
        estimateDifference(t));

    fprintf('Classification differences: %d\n', ...
        classificationDifference(t));

end

%% 5. Aggregate detection metrics

TPtotal = sum(TP,1)';
TNtotal = sum(TN,1)';
FPtotal = sum(FP,1)';
FNtotal = sum(FN,1)';

PFA = FPtotal./(FPtotal+TNtotal);
PMD = FNtotal./(FNtotal+TPtotal);

Accuracy = (TPtotal+TNtotal)./ ...
    (TPtotal+TNtotal+FPtotal+FNtotal);

F1 = 2*TPtotal./(2*TPtotal+FPtotal+FNtotal);

detectionTable = table(algorithm, ...
    TPtotal,TNtotal,FPtotal,FNtotal, ...
    PFA,PMD,Accuracy,F1);

%% 6. Aggregate numerical metrics

MaxInverseError = max(inverseError,[],1)';
MaxResidualError = max(residualError,[],1)';
MaxHermitianError = max(hermitianError,[],1)';
MaxConditionNumber = max(conditionNumber,[],1)';
MinEigenvalue = min(minimumEigenvalue,[],1)';

MaxPeakActivity = max(peakActivity,[],1)';
MaxPeakInverseError = max(peakInverseError,[],1)';

MaxRecoveryResidual = ...
    max(recoveryResidual,[],1,'omitnan')';

CholeskyFailures = sum(choleskyFailures,1)';

InverseCholeskyFailures = ...
    sum(inverseCholeskyFailures,1)';

RecoveryFailures = sum(recoveryFailures,1)';

numericalTable = table(algorithm, ...
    MaxInverseError,MaxResidualError, ...
    MaxHermitianError,MaxConditionNumber, ...
    MinEigenvalue,MaxPeakActivity, ...
    MaxPeakInverseError,MaxRecoveryResidual, ...
    CholeskyFailures,InverseCholeskyFailures, ...
    RecoveryFailures);

%% 7. Computational workload

CoordinateVisits = sum(coordinateVisits,1)';
CovarianceUpdates = sum(covarianceUpdates,1)';
RecursiveUpdates = sum(recursiveUpdates,1)';
RootCalls = sum(rootCalls,1)';
Recoveries = sum(recoveryCount,1)';
MeanSweeps = mean(sweeps,1)';
MeanRuntime = mean(runtime,1)';

workloadTable = table(algorithm, ...
    CoordinateVisits,CovarianceUpdates, ...
    RecursiveUpdates,RootCalls,Recoveries, ...
    MeanSweeps,MeanRuntime);

%% 8. Arithmetic complexity

L = size(S,1);

% Paired matrix-vector calculations:
% Two strongest APs per coordinate visit.
% One pair per recursive covariance update.
% Recovery/reconstruction arithmetic excluded.

pairedEvents = 2*CoordinateVisits + RecursiveUpdates;

PairedMACs = [ ...
    2*L^2*pairedEvents(1); ...
      L^2*pairedEvents(2)];

MACReduction = ...
    100*(1-PairedMACs(2)/PairedMACs(1));

RuntimeReduction = ...
    100*(1-MeanRuntime(2)/MeanRuntime(1));

%% 9. Acceptance tests

% Previously measured A1 regression result.
expectedConfusion = [209 1789 2 0];

actualConfusion = [TPtotal,TNtotal,FPtotal,FNtotal];

referenceReproduction = ...
    isequal(actualConfusion(1,:),expectedConfusion);

detectionPreservation = ...
    all(classificationDifference==0) && ...
    isequal(actualConfusion(1,:),actualConfusion(2,:));

workloadPreservation = ...
    isequal(coordinateVisits(:,1),coordinateVisits(:,2)) && ...
    isequal(covarianceUpdates(:,1),covarianceUpdates(:,2)) && ...
    isequal(recursiveUpdates(:,1),recursiveUpdates(:,2)) && ...
    isequal(rootCalls(:,1),rootCalls(:,2)) && ...
    isequal(recoveryCount(:,1),recoveryCount(:,2)) && ...
    isequal(sweeps(:,1),sweeps(:,2));

requiredMetricsAvailable = ...
    all(isfinite(inverseError(:))) && ...
    all(isfinite(residualError(:))) && ...
    all(isfinite(hermitianError(:))) && ...
    all(isfinite(conditionNumber(:))) && ...
    all(isfinite(minimumEigenvalue(:))) && ...
    all(isfinite(peakInverseError(:))) && ...
    all(isfinite(recoveryResidual(recoveryCount>0)));

numericalStability = ...
    requiredMetricsAvailable && ...
    all(inverseError(:)<=stabilityTolerance) && ...
    all(residualError(:)<=stabilityTolerance) && ...
    all(hermitianError(:)<=stabilityTolerance) && ...
    all(peakInverseError(:)<=stabilityTolerance) && ...
    all(recoveryResidual(recoveryCount>0) ...
        <=stabilityTolerance) && ...
    all(minimumEigenvalue(:)>0) && ...
    all(choleskyFailures(:)==0) && ...
    all(inverseCholeskyFailures(:)==0) && ...
    all(recoveryFailures(:)==0);

estimateAgreement = ...
    all(estimateDifference<=estimateTolerance);

testNames = [
    "Reference reproduction"
    "Detection preservation"
    "Workload preservation"
    "Required metrics available"
    "Numerical stability"
    "Estimate agreement"
];

testPassed = [
    referenceReproduction
    detectionPreservation
    workloadPreservation
    requiredMetricsAvailable
    numericalStability
    estimateAgreement
];

acceptanceTable = table(testNames,testPassed);

allPassed = all(testPassed);

%% 10. Display results

fprintf('\n====================================\n');
fprintf('DETECTION PERFORMANCE\n');
fprintf('====================================\n');

disp(detectionTable);

fprintf('\n====================================\n');
fprintf('NUMERICAL STABILITY\n');
fprintf('====================================\n');

disp(numericalTable);

fprintf('\n====================================\n');
fprintf('COMPUTATIONAL WORKLOAD\n');
fprintf('====================================\n');

disp(workloadTable);

fprintf('\nPaired MAC terms: %.0f -> %.0f\n', ...
    PairedMACs(1),PairedMACs(2));

fprintf('Theoretical paired MAC reduction: %.6f%%\n', ...
    MACReduction);

fprintf('Diagnostic runtime reduction: %.6f%%\n', ...
    RuntimeReduction);

fprintf('Maximum estimate difference: %.12e\n', ...
    max(estimateDifference));

fprintf('Total classification differences: %d\n', ...
    sum(classificationDifference));

fprintf('\n====================================\n');
fprintf('ACCEPTANCE TESTS\n');
fprintf('====================================\n');

disp(acceptanceTable);

if allPassed

    fprintf('[PASS] V6.4.3 verification completed.\n');

else

    fprintf('[REVIEW] One or more tests failed.\n');

end

%% 11. Generate plots

f = gobjects(6,1);

f(1) = figure('Name','V6.4.3 Detection');

bar(100*[PFA PMD]');

set(gca,'XTickLabel',{'PFA','PMD'});
ylabel('Probability (%)');
title('Verified Detection Performance');
legend(algorithm,'Location','best');
grid on;

f(2) = figure('Name','V6.4.3 Inverse Stability');

subplot(2,1,1);

semilogy(1:T,inverseError,'-o','LineWidth',1.5);
hold on;
yline(stabilityTolerance,'--','Investigation threshold');
xlabel('Trial');
ylabel('Relative inverse error');
title('Covariance Inverse Accuracy');
legend(algorithm,'Location','best');
grid on;

subplot(2,1,2);

semilogy(1:T,residualError,'-s','LineWidth',1.5);
hold on;
yline(stabilityTolerance,'--','Investigation threshold');
xlabel('Trial');
ylabel('Relative residual error');
title('Covariance Residual Accuracy');
legend(algorithm,'Location','best');
grid on;

f(3) = figure('Name','V6.4.3 Hermitian Stability');

semilogy(1:T,hermitianError,'-o','LineWidth',1.5);
xlabel('Trial');
ylabel('Relative Hermitian error');
title('Hermitian Symmetry Preservation');
legend(algorithm,'Location','best');
grid on;

f(4) = figure('Name','V6.4.3 Workload');

subplot(2,1,1);

bar(coordinateVisits);
xlabel('Trial');
ylabel('Coordinate visits');
title('Coordinate Visit Comparison');
legend(algorithm,'Location','best');
grid on;

subplot(2,1,2);

bar(covarianceUpdates);
xlabel('Trial');
ylabel('AP covariance updates');
title('Covariance Update Comparison');
legend(algorithm,'Location','best');
grid on;

f(5) = figure('Name','V6.4.3 Estimate Agreement');

plot(1:T,estimateDifference,'-o','LineWidth',1.5);
xlabel('Trial');
ylabel('Maximum absolute difference');
title('Normalized Activity Estimate Agreement');
grid on;

f(6) = figure('Name','V6.4.3 Arithmetic Complexity');

bar(PairedMACs/1e6);
set(gca,'XTickLabel',cellstr(algorithm));
ylabel('Million complex MAC terms');
title('Theoretical Paired Matrix-Vector Complexity');
grid on;

%% 12. Save reproducible evidence

stamp = char(datetime('now', ...
    'Format','yyyyMMdd_HHmmssSSS'));

outDir = fullfile(root,'06_Results','MATLAB', ...
    ['V643_' stamp]);

mkdir(outDir);

save(fullfile(outDir,'v643_verification.mat'), ...
    'inputFile','threshold','tauD', ...
    'stabilityTolerance','estimateTolerance', ...
    'detectionTable','numericalTable', ...
    'workloadTable','acceptanceTable','allPassed', ...
    'TP','TN','FP','FN', ...
    'inverseError','residualError','hermitianError', ...
    'conditionNumber','minimumEigenvalue', ...
    'peakActivity','peakInverseError', ...
    'recoveryResidual','recoveryCount', ...
    'recoveryFailures','choleskyFailures', ...
    'inverseCholeskyFailures','coordinateVisits', ...
    'covarianceUpdates','recursiveUpdates', ...
    'rootCalls','sweeps','checkedSweeps','runtime', ...
    'estimates','predictions','statistics', ...
    'diagnostics','estimateDifference', ...
    'classificationDifference','PairedMACs', ...
    'MACReduction','RuntimeReduction');

writetable(detectionTable, ...
    fullfile(outDir,'detection_summary.csv'));

writetable(numericalTable, ...
    fullfile(outDir,'numerical_summary.csv'));

writetable(workloadTable, ...
    fullfile(outDir,'workload_summary.csv'));

writetable(acceptanceTable, ...
    fullfile(outDir,'acceptance_tests.csv'));

for i = 1:numel(f)

    savefig(f(i),fullfile(outDir, ...
        sprintf('figure_%02d.fig',i)));

    exportgraphics(f(i),fullfile(outDir, ...
        sprintf('figure_%02d.png',i)), ...
        'Resolution',200);

end

scriptPath = [mfilename('fullpath') '.m'];

if isfile(scriptPath)
    copyfile(scriptPath,outDir);
end

fprintf('\nResults saved to:\n%s\n',outDir);

fprintf('\n====================================\n');
fprintf('V6.4.3 EXPERIMENT COMPLETED\n');
fprintf('====================================\n');

%% Local function: checked diagnostic extraction

function result = checkedMetric(dg,name,checked,operation)

    assert(isfield(dg,name), ...
        'Missing diagnostic field: %s',name);

    values = dg.(name);

    assert(size(values,1)==numel(checked), ...
        'Unexpected diagnostic dimensions: %s',name);

    values = double(values(checked,:));

    assert(~isempty(values), ...
        'Empty diagnostic field: %s',name);

    assert(isreal(values), ...
        'Complex diagnostic field: %s',name);

    assert(all(isfinite(values(:))), ...
        'Nonfinite diagnostic field: %s',name);

    assert(all(values(:)>=0), ...
        'Negative diagnostic field: %s',name);

    switch operation

        case 'max'
            result = max(values(:));

        case 'min'
            result = min(values(:));

        case 'sum'
            result = sum(values(:));

        otherwise
            error('Unknown diagnostic operation.');

    end

end
