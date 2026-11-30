%% ================================================================
%  epsilon_sensitivity.m
%  Sensitivity of F-MCC steady-state MSD / convergence speed to the
%  regularization constant epsilon (Section 4.3, Table 1, Figure 1).
%  Protocol: alpha = 0.85 fixed, N = 2000, 60 Monte Carlo trials,
%  p = 0.05, otherwise identical to Section 6.2 (F_MCC_full_simulation).
% ================================================================
clear; clc; close all;
rng(0);

L          = 16;
sigma_bg2  = 1e-3;
sigma_imp2 = 100;
p_imp      = 0.05;

eta_f    = 0.04;  alpha_f = 0.85;
sigma_f  = 1.0;

N = 2000; trials = 60;
eps_list = [1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1];
ss_MSD   = zeros(size(eps_list));
conv_it  = zeros(size(eps_list));

for ei = 1:length(eps_list)
    eps_f = eps_list(ei);
    MSDc = zeros(N,1);
    for t = 1:trials
        wo = randn(L,1); wo = wo/norm(wo);
        w = zeros(L,1); xbuf = zeros(L,1);
        for n = 1:N
            xbuf = [randn(); xbuf(1:end-1)];
            b  = (rand() < p_imp);
            vn = sqrt(sigma_bg2)*randn() + b*sqrt(sigma_imp2)*randn();
            dn = wo.'*xbuf + vn;
            e = dn - w.'*xbuf;
            g = exp(-e^2/(2*sigma_f^2));
            frac_term = (abs(w)+eps_f).^(1-alpha_f);
            w = w + eta_f*g*e*(xbuf.*frac_term);
            MSDc(n) = MSDc(n) + norm(wo-w)^2;
        end
    end
    MSDc = 10*log10(MSDc/trials);
    ss_MSD(ei) = mean(MSDc(end-199:end));
    idx = find(MSDc <= ss_MSD(ei)+3, 1,'first');
    if isempty(idx); idx = NaN; end
    conv_it(ei) = idx;
end

fprintf('\n[Table 1] epsilon sensitivity (alpha=0.85, N=2000, 60 trials, p=0.05):\n');
for ei = 1:length(eps_list)
    fprintf('   eps=%.0e  steady-state MSD=%.2f dB  iterations=%d\n', eps_list(ei), ss_MSD(ei), conv_it(ei));
end

figure('Position',[100 100 800 450]);
[ax,h1,h2] = plotyy(1:length(eps_list), ss_MSD, 1:length(eps_list), conv_it, 'plot','plot');
set(ax(1),'XTick',1:length(eps_list),'XTickLabel',{'1e-6','1e-5','1e-4','1e-3','1e-2','1e-1','1'});
set(h1,'Marker','o','LineWidth',1.6); set(h2,'Marker','s','LineWidth',1.6);
xlabel('Regularization constant \epsilon');
ylabel(ax(1),'Steady-state MSD (dB)'); ylabel(ax(2),'Iterations to converge');
title('Sensitivity of F-MCC to \epsilon (\alpha=0.85, 60 Monte Carlo trials)'); grid on;
legend('Steady-state MSD','Convergence iterations','Location','north');
print('fig1_epsilon_sensitivity.png','-dpng','-r300');

fprintf('\nDone.\n');
