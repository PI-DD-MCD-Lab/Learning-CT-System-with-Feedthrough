function [K,dK] = rkhs_frf_kernel(kernel,w1,w2,theta)
% Seven continuous-time FRF kernels; dK contains derivatives w.r.t. theta.
% DC:    [log(alpha),log(beta),log(lambda),log(sigmaV2)]
% H1:    [log(alpha1),log(lambda),log(sigmaV2)]
% H2:    [log(alpha1),log(lambda),log(alpha2),log(sigmaV2)]
% AMLS1: [log(alpha1),log(lambda),log(beta1),asinh(beta2),log(sigmaV2)]
% AMLS2: [log(alpha1),log(lambda),log(alpha2),log(beta1),asinh(beta2),log(sigmaV2)]
% AMLS3: [log(alpha1),log(lambda),log(beta1),log(sigmaV2)]
% AMLS4: [log(alpha1),log(lambda),log(alpha2),log(beta1),log(sigmaV2)]
% H1 = lambda/(alpha1+1i*(w-w')); H2 = alpha2+H1.
% AMLS1/2 = G2(w)*conj(G2(w'))*H1/H2, G2(w)=beta2+1/(beta1+1i*w).
% AMLS3/4 = G1(w)*conj(G1(w'))*H1/H2, G1(w)=1/(beta1+1i*w).
% DC uses the paper's alpha,beta: lambda*exp(-beta*(t+t')/2-alpha*abs(t-t')).
% The final coordinate is log noise variance and has zero kernel derivative.

kernel = upper(kernel);
w1 = w1(:);
w2 = w2(:).';
theta = theta(:);
Delta = bsxfun(@minus,w1,w2);
wantDerivatives = nargout > 1;
if wantDerivatives
    dK = repmat({zeros(size(Delta))},numel(theta),1);
end

if strcmp(kernel,'DC')
    alpha = exp(theta(1));
    beta = exp(theta(2));
    lambda = exp(theta(3));
    R1 = 1./(alpha+beta/2+1i*w1);
    R2 = 1./(alpha+beta/2-1i*w2);
    R = bsxfun(@plus,R1,R2);
    Den = beta+1i*Delta;
    K = lambda*R./Den;
    if wantDerivatives
        dR = -bsxfun(@plus,R1.^2,R2.^2);
        dK{1} = lambda*alpha*dR./Den;
        dK{2} = lambda*beta*(dR./(2*Den)-R./Den.^2);
        dK{3} = K;
    end
    return
end

alpha1 = exp(theta(1));
lambda = exp(theta(2));
Den = alpha1+1i*Delta;
H1 = lambda./Den;
hasAtom = any(strcmp(kernel,{'CAS2','AMLS22','AMLS12'}));
isAMLS = any(strcmp(kernel,{'AMLS11','AMLS12','AMLS21','AMLS22'}));
hasBeta2 = any(strcmp(kernel,{'AMLS21','AMLS22'}));
H = H1;
if hasAtom
    alpha2 = exp(theta(3));
    H = H+alpha2;
end

if isAMLS
    ib = 3+hasAtom;
    beta1 = exp(theta(ib));
    beta2 = 0;
    if hasBeta2
        beta2 = sinh(theta(ib+1));
    end
    g1 = beta2+1./(beta1+1i*w1);
    g2c = beta2+1./(beta1-1i*w2);
    Q = g1*g2c;
    K = Q.*H;
else
    Q = ones(size(Delta));
    K = H;
end

if wantDerivatives
    dK{1} = Q.*(-lambda*alpha1./Den.^2);
    dK{2} = Q.*H1;
    if hasAtom
        dK{3} = alpha2*Q;
    end
    if isAMLS
        dg1 = -beta1./(beta1+1i*w1).^2;
        dg2c = -beta1./(beta1-1i*w2).^2;
        dK{ib} = (dg1*g2c+g1*dg2c).*H;
        if hasBeta2
            dK{ib+1} = cosh(theta(ib+1))*bsxfun(@plus,g1,g2c).*H;
        end
    end
end
end
