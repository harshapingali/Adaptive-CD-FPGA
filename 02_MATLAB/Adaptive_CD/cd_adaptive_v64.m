% V6.3: Risk-triggered stable covariance update
% Derived from V6.2 and GPLv2 reference implementation.

function [x_hat,stats,diagA3] = ...
    cd_adaptive_v64(sigma_sqr,Beta,Y,S,tauD)

    if nargin < 5
        tauD = 1e-4;
    end

    assert(isscalar(tauD) && isfinite(tauD));
    assert(tauD>=0 && tauD<=1);

    assert(isreal(Beta));
    assert(all(isfinite(Beta),'all'));
    assert(all(Beta>=0,'all'));

    scale = max(Beta,[],2);

    assert(all(scale>0));

    B = Beta./scale;

    [x_hat,stats,diagA3] = ...
        cd_v64_hermitian_core(sigma_sqr,B,Y,S,tauD);

end
