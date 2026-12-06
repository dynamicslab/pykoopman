function run_reference(refdir, indir, outdir)
%RUN_REFERENCE Run Colbrook's reference routines on the stored inputs.
%
%   run_reference(refdir, indir, outdir) loads inputs_<case>.mat from indir
%   (written by make_inputs.py), calls the reference routines in refdir and
%   saves reference_<case>.mat to outdir. README.md in this folder lists the
%   reference files and their pinned commits.
%
%   The three lines marked "official inline computation" are taken from
%   chapter_11/damped_Duffing_oscillator_example.m (lines 60, 61 and 107) of
%   https://github.com/MColbrook/spectralcomputations at commit 8e7d5e469168,
%   MIT license, copyright (c) 2026 Matthew Colbrook. The dense counterparts
%   of the eigs calls form the same matrices as KoopPseudoSpecQR.m and
%   KoopPseudoSpec.m of that repository.

addpath(refdir, '-end');
names = {'duffing', 'pendulum', 'gauss_map'};
for c = 1:numel(names)
    name = names{c};
    out = load(fullfile(indir, ['inputs_' name '.mat']));
    PX = out.PX; PY = out.PY; W = out.W(:);
    z_pts = out.z_pts(:); z_pts2 = out.z_pts2(:);
    n = size(PX, 2);
    out.matlab_version = version;

    % Galerkin matrices, by their definition
    G = PX'*(W.*PX); A = PX'*(W.*PY); L = PY'*(W.*PY);
    out.G = G; out.A = A; out.L = L;

    % reference: pseudospectra from the data and from the matrices
    out.RES_qr = KoopPseudoSpecQR(PX, PY, W, z_pts, 'Parallel', 'off');
    [~, out.RES2_qr, out.V2_qr] = KoopPseudoSpecQR(PX, PY, W, [], ...
        'Parallel', 'off', 'z_pts2', z_pts2);
    out.RES_gal = KoopPseudoSpec(G, A, L, z_pts, 'Parallel', 'off');
    [~, out.RES2_gal, out.V2_gal] = KoopPseudoSpec(G, A, L, [], ...
        'Parallel', 'off', 'z_pts2', z_pts2);

    % dense eigenvalues of the same matrices, to measure the error of eigs
    [Q, Rq] = qr(sqrt(W).*PX, "econ");
    C1 = (sqrt(W).*PY)/Rq; Lq = C1'*C1; Aq = Q'*C1;
    Gs = (G+G')/2; Ls = (L+L')/2;
    [VG, DG] = eig(Gs + norm(Gs)*1e-14*eye(n));
    DG(abs(DG) > 0) = sqrt(1./abs(DG(abs(DG) > 0)));
    SQ = VG*DG*(VG');
    out.RES_qr_dense_sq = zeros(numel(z_pts), 1);
    out.RES_gal_dense_sq = zeros(numel(z_pts), 1);
    for jj = 1:numel(z_pts)
        z = z_pts(jj);
        H = Lq - z*Aq' - conj(z)*Aq + abs(z)^2*eye(n);
        out.RES_qr_dense_sq(jj) = min(eig((H+H')/2));
        H = SQ*(Ls - z*A' - conj(z)*A + abs(z)^2*Gs)*SQ;
        out.RES_gal_dense_sq(jj) = min(eig((H+H')/2));
    end

    % reference: mpEDMD in its QR form and in its Gram form
    [out.mpK, out.mpV, mpD] = mpEDMDqr(PX, PY, W);
    out.mpLAM = diag(mpD);
    [out.mpK_gram, out.mpV_gram, mpD] = mpEDMD(G, A);
    out.mpLAM_gram = diag(mpD);

    if isscalar(W)
        % official inline computation of EDMD eigenpairs and their residuals
        K = PX\PY;
        [V, LAM] = eig(K, 'vector');
        R = vecnorm(PY*V-PX*V*diag(LAM))./vecnorm(PX*V);
        out.K = K; out.V = V; out.LAM = LAM; out.R = R;
    end

    save(fullfile(outdir, ['reference_' name '.mat']), '-struct', 'out', '-v7');
    fprintf('\nsaved reference_%s.mat\n', name);
end
end
