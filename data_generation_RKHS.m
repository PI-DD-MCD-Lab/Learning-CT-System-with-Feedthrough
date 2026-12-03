function [Y,Gtrue,w] = data_generation_RKHS(N,SNRdB,Nsystems)
%DATA_GENERATION_RKHS Fill S1 and S2 from sequential continuous-time rss draws.
% Classify the original feedthrough: S1 if D==0, S2 otherwise; keep D unchanged.
% Outputs have size N-by-Nsystems-by-2, with classes S1 and S2 on dimension 3.
% rho=max(abs(poles)); w=(0:N-1)'*rho/N in rad/s.

Y = complex(zeros(N,Nsystems,2));
Gtrue = complex(zeros(N,Nsystems,2));
w = zeros(N,Nsystems,2);
count = zeros(1,2);

while any(count < Nsystems)
    [A,B,C,D] = ssdata(rss(30,1,1));
    if D == 0
        iclass = 1;
    else
        iclass = 2;
    end
    if count(iclass) == Nsystems
        continue
    end
    poles = eig(A);
    if any(real(poles) >= -1e-10*max(1,max(abs(poles))))
        continue                      % Exclude integrators before using DC.
    end

    count(iclass) = count(iclass)+1;
    isystem = count(iclass);
    rho = max(6.314*abs(poles));
    wk = (0:N-1).'*(rho/N);
    I = eye(size(A,1));
    G = complex(zeros(N,1));
    for k = 1:N
        G(k) = C*((1i*wk(k)*I-A)\B)+D;
    end
    sigmaV2 = mean(abs(G).^2)*10^(-SNRdB/10);
    Gtrue(:,isystem,iclass) = G;
    w(:,isystem,iclass) = wk;
    Y(:,isystem,iclass) = G+sqrt(sigmaV2/2)*(randn(N,1)+1i*randn(N,1));
end
end
