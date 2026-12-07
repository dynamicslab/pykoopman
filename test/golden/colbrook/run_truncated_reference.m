function run_truncated_reference(refdir, golden, outdir)
%RUN_TRUNCATED_REFERENCE Run mpEDMD of the reference on a projected dictionary.
%
%   run_truncated_reference(refdir, golden, outdir) reads PX, PY and W from
%   reference_<case>.mat in the folder golden, projects the dictionary onto
%   leading right singular vectors of the weighted data, calls the two mpEDMD
%   routines in refdir on the projected dictionary and saves
%   truncated_<case>.mat to outdir. README.md in this folder describes the
%   files.
%
%   The reference routines apply no truncation. The projection follows the
%   example mpEDMD_turbulent_flow.m (lines 21 to 23) of
%   https://github.com/MColbrook/Measure-preserving-Extended-Dynamic-Mode-Decomposition
%   at commit e473dee7b32d, which projects equally weighted snapshots and then
%   calls mpEDMD(G, A). The lines below are written for this script. They
%   scale the rows by sqrt(W), as mpEDMDqr does, so that quadrature weights
%   enter the singular value decomposition. For the weight 1/M they compute
%   what the lines of the example compute.

addpath(refdir, '-end');
names = {'duffing', 'pendulum', 'gauss_map'};
ranks = [5, 5, 8];
for c = 1:numel(names)
    name = names{c};
    stored = load(fullfile(golden, ['reference_' name '.mat']), 'PX', 'PY', 'W');
    PX = stored.PX; PY = stored.PY; W = stored.W(:);
    r = ranks(c);

    % projection onto the r leading right singular vectors of the weighted data
    [~, S, V] = svd(sqrt(W).*PX, "econ");
    V = V(:, 1:r);
    PXr = PX*V; PYr = PY*V;

    out = struct();
    out.rank = r;
    out.S = diag(S);
    out.V = V;
    out.matlab_version = version;

    % Galerkin matrices of the projected dictionary, by their definition
    G = PXr'*(W.*PXr); A = PXr'*(W.*PYr);
    out.G = G; out.A = A;

    % reference: mpEDMD in its QR form and in its Gram form
    [out.mpK, out.mpV, mpD] = mpEDMDqr(PXr, PYr, W);
    out.mpLAM = diag(mpD);
    [out.mpK_gram, out.mpV_gram, mpD] = mpEDMD(G, A);
    out.mpLAM_gram = diag(mpD);

    save(fullfile(outdir, ['truncated_' name '.mat']), '-struct', 'out', '-v7');
    fprintf('saved truncated_%s.mat: %d of %d directions\n', name, r, size(PX, 2));
end
end
