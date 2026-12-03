clearvars
close all
% Global continuous-time FRF experiments for Section se:gp_drt_amls.
% Run this script from the folder containing the supporting MATLAB files.
parallel_mode=1;

%% Data generation settings
if parallel_mode == 1 
c = parcluster('local'); 
c.NumWorkers = 70; 
parpool(70);
N = 200;                 % Number of observed frequencies (w in rad/s).
Nsystems = 1000;             % Systems per class; set to 1000 for the manuscript.
NumStarts = 25;            % For example, use 20 for the larger experiment.
else 
N = 200;                 % Number of observed frequencies (w in rad/s).
Nsystems = 3;             % Systems per class; set to 1000 for the manuscript.
NumStarts = 10;            % For example, use 20 for the larger experiment.
end

SNRdBList = [20 60];       % Retained from the supplied IFAC main script.
Vclass = {'S1', 'S2'};
Vkernel = {'DC', 'CAS1', 'CAS2', 'AMLS11', 'AMLS12', 'AMLS21', 'AMLS22'};
ker_num = length(Vkernel);
MeanMSE = zeros(ker_num, length(Vclass), length(SNRdBList));
pemOptions = tfestOptions('InitialCondition','zero'); % Direct FRF measurements have no transient.

for isnr = 1:length(SNRdBList)
    SNRdB = SNRdBList(isnr);
    % Fill both classes before fitting; reuse systems and noise draws across SNRs.
    rng(1)
    [Yall,GtrueAll,wAll] = data_generation_RKHS(N,SNRdB,Nsystems);
       fprintf('System generation completed\n');
    for iclass = 1:length(Vclass)
        systemClass = Vclass{iclass};

        % Estimates from all systems in the current class/SNR condition.
        GGPR = complex(zeros(ker_num, N, Nsystems));
        CGPR = cell(ker_num, Nsystems); % Full posterior covariance matrices.
        HGPR = cell(ker_num, Nsystems); % Kernel hyperparameters, physical units.
        NGPR = zeros(ker_num, Nsystems); % Estimated noise variance E|V|^2.
        OGPR = zeros(ker_num, Nsystems); % Optimal negative log likelihood.
        MSEGPR = zeros(ker_num, Nsystems);
        %MSEPEM= zeros(30, Nsystems);
        parfor isystem = 1:Nsystems
            Y = Yall(:,isystem,iclass);
            Gtrue = GtrueAll(:,isystem,iclass);
            w = wAll(:,isystem,iclass);
   fprintf('No. %d systems estimation start\n', isystem);
            %% Global GPR
            % Positive kernel parameters use [exp(-5),exp(5)]. Noise variance
            % uses [P_Y*exp(-20),P_Y], with P_Y=mean(abs(Y).^2), for each fit.
            for iker = 1:ker_num
                % Fit all N frequency samples together, once per kernel.
                [Ghat, CGPR{iker,isystem}, HGPR{iker,isystem}, ...
                    NGPR(iker,isystem), OGPR(iker,isystem)] = ...
                    lgpr_local_frf(Vkernel{iker}, w, Y, NumStarts);
                GGPR(iker,:,isystem) = Ghat.';
                MSEGPR(iker,isystem) = mean(abs(Ghat - Gtrue).^2)/ mean(abs(Gtrue).^2);
            end
      
%             data = iddata(Y,ones(N,1), 0,'Frequency',w);
%             for n=1:30
%                 if iclass == 1
%                     Gpem = squeeze(freqresp(tfest(data,n,n-1,pemOptions),w));
%                 else
%                     Gpem = squeeze(freqresp(tfest(data,n,n,pemOptions),w));
%                 end
%                 MSEPEM(n,isystem)=mean(abs(Gpem - Gtrue).^2)/ mean(abs(Gtrue).^2);
%             end
        end

        %% Evaluation
        text=['Data/TAC26_SNR-' num2str(SNRdB) '_S' num2str(iclass) '.mat'];
        save(text,'GGPR','CGPR','HGPR','NGPR','OGPR','MSEGPR')
    end
end

% MeanMSE(kernel, class, SNR) retains the aggregate results of all conditions.
% GGPR, CGPR, HGPR, NGPR, OGPR and MSEGPR retain the final condition's trials.
