function [Ghat,CovG,hp,sigmaV2,obj] = lgpr_local_frf(kernel,w,Y,NumStarts)
% Global GP for direct continuous-time measurements Y(k)=G(j*w(k))+V(k).
% Outputs: FRF mean, full latent posterior covariance, kernel parameters,
% complex noise variance E|V|^2, and minimized negative log marginal likelihood.
% All outputs use the original frequency/response units; obj omits N*log(pi).
% hp: DC=[alpha,beta,lambda]; H1=[alpha1,lambda]; H2=[alpha1,lambda,alpha2];
% AMLS1=[alpha1,lambda,beta1,beta2]; AMLS2=[alpha1,lambda,alpha2,beta1,beta2].
% AMLS3=[alpha1,lambda,beta1]; AMLS4=[alpha1,lambda,alpha2,beta1].
% AMLS3/4 use G1(w)=1/(beta1+1i*w), multiplying H1/H2 respectively.
% Positive kernel parameters lie in [exp(-5),exp(5)].
% sigmaV2 lies in [P_Y*exp(-20),P_Y], where P_Y=mean(abs(Y).^2)>0.
% beta2 is real and is tuned separately in [-100,100].
% One global fit, no transient, no conjugate-symmetry constraint.

w = w(:); Y = Y(:); N = numel(Y);
P_Y = mean(abs(Y).^2);
validateattributes(P_Y,{'numeric'},{'scalar','real','finite','positive'}, ...
    mfilename,'P_Y');
[theta0,lb,ub,starts] = initial_parameters(kernel,NumStarts,P_Y);
fun = @(theta) marginal_likelihood(theta,kernel,w,Y);
options = optimoptions('fmincon','Algorithm','interior-point', ...
    'SpecifyObjectiveGradient',true,'Display','off', ...
    'MaxIterations',500,'MaxFunctionEvaluations',5000);
problem = createOptimProblem('fmincon','objective',fun,'x0',theta0, ...
    'lb',lb,'ub',ub,'options',options);
ms = MultiStart('Display','off','UseParallel',false);
[theta,obj] = run(ms,problem,CustomStartPointSet(starts));
theta = theta(:);

% Proper complex posterior in the original frequency and response units.
K = rkhs_frf_kernel(kernel,w,w,theta);
K = (K+K')/2;
Q = K+(exp(theta(end))+1e-12)*eye(N); % Small numerical jitter.
L = chol(Q,'lower');
Ghat = K*(L'\(L\Y));
V = L\K;
CovG = K-V'*V;
CovG = (CovG+CovG')/2;
sigmaV2 = exp(theta(end));

% Return physical kernel parameters, excluding the separately returned noise.
hp = exp(theta(1:end-1));
if any(strcmp(kernel,{'AMLS21','AMLS22'}))
    hp(end) = sinh(theta(end-1));
end
end

function [theta0,lb,ub,starts] = initial_parameters(kernel,NumStarts,P_Y)
% Optimize log(p) for each positive physical parameter p.
% The AMLS beta2 coordinate is asinh(beta2), allowing either sign.
switch kernel
    case 'DC'
        ntheta = 4; signed = [];
    case 'CAS1'
        ntheta = 3; signed = [];
    case 'CAS2'
        ntheta = 4; signed = [];
    case 'AMLS11'
        ntheta = 4; signed = [];
    case 'AMLS12'
        ntheta = 5; signed = [];
    case 'AMLS21'
        ntheta = 5; signed = 4;
    case 'AMLS22'
        ntheta = 6; signed = 5;

end
theta0 = zeros(ntheta,1); % Positive kernel parameters start at 1; beta2 at 0.
lb = -10*ones(ntheta,1);
ub =  10*ones(ntheta,1);
lb(signed)=-asinh(100); ub(signed)=asinh(100);
lb(end) = log(P_Y)-20;
ub(end) = log(P_Y);
theta0(end) = log(P_Y)-10; % Geometric midpoint of the noise-variance bounds.
starts = lb.'+rand(NumStarts,ntheta).*(ub-lb).';
starts(1,:) = theta0.';
end

function [obj,gradient] = marginal_likelihood(theta,kernel,w,Y)
% Proper-complex NLL and its analytic derivative.
[K,dK] = rkhs_frf_kernel(kernel,w,w,theta);
K = (K+K')/2;
sigmaV2 = exp(theta(end));
Q = K+(sigmaV2+1e-12)*eye(numel(Y));
[L,flag] = chol(Q,'lower');
if flag ~= 0
    obj=1e100; gradient=zeros(size(theta)); return
end
weights = L'\(L\Y);
obj = real(Y'*weights)+2*sum(log(real(diag(L))));
if nargout > 1
    A = L'\(L\eye(numel(Y)))-weights*weights';
    gradient = zeros(size(theta));
    for k = 1:numel(theta)-1
        gradient(k) = real(sum(sum(conj(A).*dK{k})));
    end
    gradient(end) = sigmaV2*real(trace(A));
end
end
