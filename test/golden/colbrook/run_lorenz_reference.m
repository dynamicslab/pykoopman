function run_lorenz_reference(refdir, indir, outdir)
%RUN_LORENZ_REFERENCE Run the reference routines on a Lorenz trajectory.
%
%   run_lorenz_reference(refdir, indir, outdir) loads inputs_lorenz.mat from
%   indir (written by make_inputs.py), builds the delay-embedding dictionary,
%   calls the reference routines in refdir and saves reference_lorenz.mat and
%   truncated_lorenz.mat to outdir. It also saves lorenz_full_matrices.mat
%   with the complete mpEDMD matrices. They are too large for the repository
%   and serve one comparison on the machine of the run. README.md in this
%   folder describes the files.
%
%   The case has the setting of Lorenz_simple_example.m of
%   https://github.com/MColbrook/Measure-preserving-Extended-Dynamic-Mode-Decomposition
%   at commit e473dee7b32d: the observable tanh((x*y - 3*z)/5) of the Lorenz
%   system, sampled every 0.1 time units, 500 delays as the dictionary, 10^4
%   snapshot pairs of weight 1/M, mpEDMDqr, and the spectral measure of the
%   observable. The trajectory comes from make_inputs.py and not from ode45,
%   and the lines below are written for this script. The line marked
%   "official inline computation" is the residual of
%   chapter_11/damped_Duffing_oscillator_example.m (line 107) of
%   https://github.com/MColbrook/spectralcomputations at commit 8e7d5e469168,
%   MIT license, copyright (c) 2026 Matthew Colbrook, applied here to the
%   eigenpairs of mpEDMD. The projection before the truncated run follows
%   mpEDMD_turbulent_flow.m, as in run_truncated_reference.m.

addpath(refdir, '-end');
given = load(fullfile(indir, 'inputs_lorenz.mat'));
g = given.g(:);
N = double(given.n_delays); M = double(given.n_pairs); r = double(given.rank);
W = 1/M;

% delay embedding as the dictionary: PX(m, j) = g(m + j - 1), PY one step later
idx = (1:M)' + (0:N-1);
PX = g(idx); PY = g(idx + 1);

out = given;
out.matlab_version = version;

% reference: mpEDMD in its QR form; the matrix is stored through its action
% on the probe vectors
[mpK, mpV, mpD] = mpEDMDqr(PX, PY, W);
mpLAM = diag(mpD);
out.mpLAM = mpLAM;
out.mpK_probe = mpK*given.probe;

% spectral measure of the observable, which is the first dictionary function:
% its weights at the eigenvalues
G = PX'*(W.*PX); A = PX'*(W.*PY);
out.MU = abs(mpV'*G(:, 1)).^2;

% official inline computation of the residuals, for the eigenpairs of mpEDMD
out.R = vecnorm(PY*mpV-PX*mpV*diag(mpLAM))./vecnorm(PX*mpV);

% reference: mpEDMD in its Gram form
[mpK_gram, mpV_gram, mpD] = mpEDMD(G, A);
out.mpLAM_gram = diag(mpD);
out.mpK_gram_probe = mpK_gram*given.probe;
out.MU_gram = abs(mpV_gram'*G(:, 1)).^2;

save(fullfile(outdir, 'reference_lorenz.mat'), '-struct', 'out', '-v7');
fprintf('saved reference_lorenz.mat\n');

% projection onto the r leading right singular vectors, then mpEDMD
[~, S, V] = svd(sqrt(W).*PX, "econ");
V = V(:, 1:r);
PXr = PX*V; PYr = PY*V;
cut = struct();
cut.rank = r;
cut.S = diag(S);
cut.V = V;
cut.matlab_version = version;
Gr = PXr'*(W.*PXr); Ar = PXr'*(W.*PYr);
cut.G = Gr; cut.A = Ar;
[cut.mpK, cut.mpV, mpD] = mpEDMDqr(PXr, PYr, W);
cut.mpLAM = diag(mpD);
[cut.mpK_gram, cut.mpV_gram, mpD] = mpEDMD(Gr, Ar);
cut.mpLAM_gram = diag(mpD);
save(fullfile(outdir, 'truncated_lorenz.mat'), '-struct', 'cut', '-v7');
fprintf('saved truncated_lorenz.mat: %d of %d directions\n', r, N);

% the complete matrices, for a comparison outside the repository
matrices = struct();
matrices.mpK = mpK; matrices.mpV = mpV;
matrices.mpK_gram = mpK_gram; matrices.mpV_gram = mpV_gram;
save(fullfile(outdir, 'lorenz_full_matrices.mat'), '-struct', 'matrices', '-v7');
fprintf('saved lorenz_full_matrices.mat\n');

% reference: pseudospectrum from the data, and the dense eigenvalues of the
% matrices that the routine passes to eigs. This part comes last, so that a
% failure in it leaves the files above as they are.
try
    z_pts = given.z_pts(:);
    out.RES_qr = KoopPseudoSpecQR(PX, PY, W, z_pts, 'Parallel', 'off');
    [Q, Rq] = qr(sqrt(W).*PX, "econ");
    C1 = (sqrt(W).*PY)/Rq; Lq = C1'*C1; Aq = Q'*C1;
    out.RES_qr_dense_sq = zeros(numel(z_pts), 1);
    for jj = 1:numel(z_pts)
        z = z_pts(jj);
        H = Lq - z*Aq' - conj(z)*Aq + abs(z)^2*eye(N);
        out.RES_qr_dense_sq(jj) = min(eig((H+H')/2));
    end
    save(fullfile(outdir, 'reference_lorenz.mat'), '-struct', 'out', '-v7');
    fprintf('\nsaved reference_lorenz.mat again, with the pseudospectrum\n');
catch err
    fprintf('\nthe pseudospectrum failed: %s\n', err.message);
end
end
