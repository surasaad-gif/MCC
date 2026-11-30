%% ================================================================
%  F-MCC: Fractional Maximum Correntropy Criterion
%  Full MATLAB simulation package (compatible with Octave >= 6)
%
%  This single script reproduces ALL results reported in the paper
%  (Tables 3-6, Figures 2-5), all sharing the single rng(0) seed set
%  below so that the whole run is deterministic end to end:
%    Experiment 1 -> Convergence comparison: LMS vs MCC vs F-MCC
%                     (Section 6.1, Figure 2)
%    Experiment 2 -> Sensitivity of F-MCC to fractional order alpha
%                     (Section 6.2, Table 3, Figure 3)
%    Experiment 3 -> Robustness vs. impulsive-noise probability p
%                     (Section 6.3, Table 4)
%    Experiment 4 -> Tracking under an abrupt (non-stationary) change
%                     (Section 6.4, Figure 4)
%    Experiment 5 -> GL-FMCC (Grunwald-Letnikov) baseline comparison,
%                     run under the SAME Bernoulli-Gaussian protocol
%                     as Experiments 1 and 3 (Section 6.6, Table 5,
%                     Table 6, Figure 5)
%  (Table 1, Figure 1 -- the epsilon-sensitivity sweep of Section 4.3 --
%   are reproduced separately by epsilon_sensitivity.m)
%
%  Author: <your name>
%  Run:  >> F_MCC_full_simulation
% ================================================================
clear; clc; close all;
rng(0);

%% ---------------- Global / common parameters --------------------
L          = 16;     % unknown system (FIR) length
sigma_bg2  = 1e-3;   % background (ambient) noise variance
sigma_imp2 = 100;    % impulse variance (heavy-tailed component)

% Algorithm hyper-parameters (tuned empirically for a fair comparison)
mu_lms   = 0.01;                       % LMS step size
mu_mcc   = 0.02;  sigma_mcc = 1.0;     % MCC step size / kernel width
eta_f    = 0.04;  alpha_f   = 0.85;    % F-MCC step size / fractional order
sigma_f  = 1.0;   eps_f     = 1e-3;    % F-MCC kernel width / singularity guard

fprintf('==================================================\n');
fprintf(' F-MCC full simulation package starting...\n');
fprintf('==================================================\n');

%% =================================================================
%  EXPERIMENT 1: Convergence comparison (LMS / MCC / F-MCC)
% =================================================================
N = 2000; trials = 100; p_imp = 0.05;

MSD_lms  = zeros(N,1);
MSD_mcc  = zeros(N,1);
MSD_fmcc = zeros(N,1);

for t = 1:trials
    wo = randn(L,1); wo = wo/norm(wo);
    w_lms = zeros(L,1); w_mcc = zeros(L,1); w_fmcc = zeros(L,1);
    xbuf = zeros(L,1);
    for n = 1:N
        xbuf = [randn(); xbuf(1:end-1)];
        b  = (rand() < p_imp);
        vn = sqrt(sigma_bg2)*randn() + b*sqrt(sigma_imp2)*randn();
        dn = wo.'*xbuf + vn;

        e_lms = dn - w_lms.'*xbuf;
        w_lms = w_lms + mu_lms*e_lms*xbuf;

        e_mcc = dn - w_mcc.'*xbuf;
        g_mcc = exp(-e_mcc^2/(2*sigma_mcc^2));
        w_mcc = w_mcc + mu_mcc*g_mcc*e_mcc*xbuf;

        e_f = dn - w_fmcc.'*xbuf;
        g_f = exp(-e_f^2/(2*sigma_f^2));
        frac_term = (abs(w_fmcc)+eps_f).^(1-alpha_f);
        w_fmcc = w_fmcc + eta_f*g_f*e_f*(xbuf.*frac_term);

        MSD_lms(n)  = MSD_lms(n)  + norm(wo-w_lms)^2;
        MSD_mcc(n)  = MSD_mcc(n)  + norm(wo-w_mcc)^2;
        MSD_fmcc(n) = MSD_fmcc(n) + norm(wo-w_fmcc)^2;
    end
end
MSD_lms_dB  = 10*log10(MSD_lms/trials);
MSD_mcc_dB  = 10*log10(MSD_mcc/trials);
MSD_fmcc_dB = 10*log10(MSD_fmcc/trials);

ss_lms  = mean(MSD_lms_dB(end-199:end));
ss_mcc  = mean(MSD_mcc_dB(end-199:end));
ss_fmcc = mean(MSD_fmcc_dB(end-199:end));
it_mcc  = find(MSD_mcc_dB  <= ss_mcc+3,  1,'first');
it_fmcc = find(MSD_fmcc_dB <= ss_fmcc+3, 1,'first');

fprintf('\n[Experiment 1] Steady-state MSD (dB): LMS=%.2f  MCC=%.2f  F-MCC=%.2f\n', ss_lms, ss_mcc, ss_fmcc);
fprintf('[Experiment 1] Iterations to converge: MCC=%d  F-MCC=%d  (speed-up = %.2fx)\n', it_mcc, it_fmcc, it_mcc/it_fmcc);

figure('Position',[100 100 800 500]);
plot(1:N, MSD_lms_dB, 'r-.', 'LineWidth',1.3); hold on;
plot(1:N, MSD_mcc_dB, 'b--', 'LineWidth',1.3);
plot(1:N, MSD_fmcc_dB,'k-',  'LineWidth',1.6);
grid on; xlabel('Iteration number, n'); ylabel('MSD (dB)');
legend('LMS','MCC','F-MCC (Proposed)','Location','northeast');
title('MSD Learning Curves under Bernoulli-Gaussian Impulsive Noise');
print('fig2_convergence.png','-dpng','-r300');

%% =================================================================
%  EXPERIMENT 2: Sensitivity of F-MCC to the fractional order alpha
% =================================================================
N2 = 2000; trials2 = 60;
alphas  = [0.5 0.6 0.7 0.75 0.85 0.95 1.0];
ss_MSD  = zeros(size(alphas));
conv_it = zeros(size(alphas));

for ai = 1:length(alphas)
    a = alphas(ai);
    MSDc = zeros(N2,1);
    for t = 1:trials2
        wo = randn(L,1); wo = wo/norm(wo);
        w = zeros(L,1); xbuf = zeros(L,1);
        for n = 1:N2
            xbuf = [randn(); xbuf(1:end-1)];
            b  = (rand() < p_imp);
            vn = sqrt(sigma_bg2)*randn() + b*sqrt(sigma_imp2)*randn();
            dn = wo.'*xbuf + vn;
            e = dn - w.'*xbuf;
            g = exp(-e^2/(2*sigma_f^2));
            frac_term = (abs(w)+eps_f).^(1-a);
            w = w + eta_f*g*e*(xbuf.*frac_term);
            MSDc(n) = MSDc(n) + norm(wo-w)^2;
        end
    end
    MSDc = 10*log10(MSDc/trials2);
    ss_MSD(ai) = mean(MSDc(end-199:end));
    idx = find(MSDc <= ss_MSD(ai)+3, 1,'first');
    if isempty(idx); idx = NaN; end
    conv_it(ai) = idx;
end

fprintf('\n[Experiment 2] alpha sensitivity:\n');
for ai = 1:length(alphas)
    fprintf('   alpha=%.2f  steady-state MSD=%.2f dB  iterations=%d\n', alphas(ai), ss_MSD(ai), conv_it(ai));
end

figure('Position',[100 100 800 450]);
[ax,h1,h2] = plotyy(alphas, ss_MSD, alphas, conv_it, 'plot','plot');
set(h1,'Marker','o','LineWidth',1.6); set(h2,'Marker','s','LineWidth',1.6);
xlabel('Fractional order \alpha');
ylabel(ax(1),'Steady-state MSD (dB)'); ylabel(ax(2),'Iterations to converge');
title('Effect of Fractional Order \alpha on F-MCC Performance'); grid on;
legend('Steady-state MSD','Convergence iterations','Location','north');
print('fig3_alpha_tradeoff.png','-dpng','-r300');

%% =================================================================
%  EXPERIMENT 3: Robustness across impulsive-noise probabilities
% =================================================================
N3 = 2000; trials3 = 60;
p_list  = [0.01 0.05 0.10 0.20];
ss_lms3  = zeros(size(p_list));
ss_mcc3  = zeros(size(p_list));
ss_fmcc3 = zeros(size(p_list));

for pi_idx = 1:length(p_list)
    p = p_list(pi_idx);
    Ml = zeros(N3,1); Mm = zeros(N3,1); Mf = zeros(N3,1);
    for t = 1:trials3
        wo = randn(L,1); wo = wo/norm(wo);
        w_lms = zeros(L,1); w_mcc = zeros(L,1); w_fmcc = zeros(L,1);
        xbuf = zeros(L,1);
        for n = 1:N3
            xbuf = [randn(); xbuf(1:end-1)];
            b  = (rand() < p);
            vn = sqrt(sigma_bg2)*randn() + b*sqrt(sigma_imp2)*randn();
            dn = wo.'*xbuf + vn;

            e_lms = dn - w_lms.'*xbuf;
            w_lms = w_lms + mu_lms*e_lms*xbuf;

            e_mcc = dn - w_mcc.'*xbuf;
            g_mcc = exp(-e_mcc^2/(2*sigma_mcc^2));
            w_mcc = w_mcc + mu_mcc*g_mcc*e_mcc*xbuf;

            e_f = dn - w_fmcc.'*xbuf;
            g_f = exp(-e_f^2/(2*sigma_f^2));
            frac_term = (abs(w_fmcc)+eps_f).^(1-alpha_f);
            w_fmcc = w_fmcc + eta_f*g_f*e_f*(xbuf.*frac_term);

            Ml(n) = Ml(n) + norm(wo-w_lms)^2;
            Mm(n) = Mm(n) + norm(wo-w_mcc)^2;
            Mf(n) = Mf(n) + norm(wo-w_fmcc)^2;
        end
    end
    ss_lms3(pi_idx)  = mean(10*log10(Ml(end-199:end)/trials3));
    ss_mcc3(pi_idx)  = mean(10*log10(Mm(end-199:end)/trials3));
    ss_fmcc3(pi_idx) = mean(10*log10(Mf(end-199:end)/trials3));
end

fprintf('\n[Experiment 3] Robustness vs. impulsive-noise probability p:\n');
fprintf('   p     LMS(dB)   MCC(dB)   F-MCC(dB)\n');
for pi_idx = 1:length(p_list)
    fprintf('   %.2f  %7.2f   %7.2f   %7.2f\n', p_list(pi_idx), ss_lms3(pi_idx), ss_mcc3(pi_idx), ss_fmcc3(pi_idx));
end

%% =================================================================
%  EXPERIMENT 4: Tracking under an abrupt (non-stationary) change
% =================================================================
N4 = 3000; trials4 = 80; switch_n = 1500;
MSD_lms4 = zeros(N4,1); MSD_mcc4 = zeros(N4,1); MSD_fmcc4 = zeros(N4,1);

for t = 1:trials4
    wo1 = randn(L,1); wo1 = wo1/norm(wo1);
    wo2 = randn(L,1); wo2 = wo2/norm(wo2);
    w_lms = zeros(L,1); w_mcc = zeros(L,1); w_fmcc = zeros(L,1);
    xbuf = zeros(L,1);
    for n = 1:N4
        wo = wo1; if n > switch_n; wo = wo2; end
        xbuf = [randn(); xbuf(1:end-1)];
        b  = (rand() < p_imp);
        vn = sqrt(sigma_bg2)*randn() + b*sqrt(sigma_imp2)*randn();
        dn = wo.'*xbuf + vn;

        e_lms = dn - w_lms.'*xbuf;
        w_lms = w_lms + mu_lms*e_lms*xbuf;

        e_mcc = dn - w_mcc.'*xbuf;
        g_mcc = exp(-e_mcc^2/(2*sigma_mcc^2));
        w_mcc = w_mcc + mu_mcc*g_mcc*e_mcc*xbuf;

        e_f = dn - w_fmcc.'*xbuf;
        g_f = exp(-e_f^2/(2*sigma_f^2));
        frac_term = (abs(w_fmcc)+eps_f).^(1-alpha_f);
        w_fmcc = w_fmcc + eta_f*g_f*e_f*(xbuf.*frac_term);

        MSD_lms4(n)  = MSD_lms4(n)  + norm(wo-w_lms)^2;
        MSD_mcc4(n)  = MSD_mcc4(n)  + norm(wo-w_mcc)^2;
        MSD_fmcc4(n) = MSD_fmcc4(n) + norm(wo-w_fmcc)^2;
    end
end
MSD_lms4_dB  = 10*log10(MSD_lms4/trials4);
MSD_mcc4_dB  = 10*log10(MSD_mcc4/trials4);
MSD_fmcc4_dB = 10*log10(MSD_fmcc4/trials4);

ss_mcc4  = mean(MSD_mcc4_dB(end-199:end));
ss_fmcc4 = mean(MSD_fmcc4_dB(end-199:end));
it_mcc4  = find(MSD_mcc4_dB(switch_n+1:end)  <= ss_mcc4+3,  1,'first');
it_fmcc4 = find(MSD_fmcc4_dB(switch_n+1:end) <= ss_fmcc4+3, 1,'first');

fprintf('\n[Experiment 4] Re-convergence after abrupt change at n=%d:\n', switch_n);
fprintf('   MCC=%d iterations   F-MCC=%d iterations  (speed-up = %.2fx)\n', it_mcc4, it_fmcc4, it_mcc4/it_fmcc4);

figure('Position',[100 100 800 500]);
plot(1:N4, MSD_lms4_dB, 'r-.', 'LineWidth',1.3); hold on;
plot(1:N4, MSD_mcc4_dB, 'b--', 'LineWidth',1.3);
plot(1:N4, MSD_fmcc4_dB,'k-',  'LineWidth',1.6);
yl = ylim(); plot([switch_n switch_n], yl, 'g:', 'LineWidth',1.5);
grid on; xlabel('Iteration number, n'); ylabel('MSD (dB)');
legend('LMS','MCC','F-MCC (Proposed)','System change','Location','northeast');
title('Tracking Performance under an Abrupt System Change');
print('fig4_tracking.png','-dpng','-r300');

fprintf('\n==================================================\n');
fprintf(' All experiments completed. Figures saved as PNG.\n');
fprintf('==================================================\n');

%% =================================================================
%  EXPERIMENT 5: GL-FMCC baseline (Grünwald--Letnikov) under the SAME
%  Bernoulli-Gaussian protocol as Section 5 / Experiments 1 and 3.
%  Reproduces Table 5, Table 6, and Figure 5.
% =================================================================
alpha_gl = alpha_f;   % 0.85, same fractional order used for F-MCC
N_gl     = 5;          % truncation length of the GL series
c_gl = zeros(N_gl+1,1); c_gl(1) = 1.0;
for j = 1:N_gl
    num = 1.0;
    for k = 0:j-1
        num = num * (alpha_gl - k);
    end
    c_gl(j+1) = ((-1)^j) * num / factorial(j);
end
fprintf('\n[Experiment 5] GL coefficients (alpha=%.2f, N=%d) sum to %.4f\n', alpha_gl, N_gl, sum(c_gl));

N5 = 2000; trials5 = 100; p5 = 0.05;
mu_gl_acc   = 0.085;   % accuracy-tuned
mu_gl_speed = 0.30;    % speed-matched

MSD_gl_acc   = zeros(N5,1);
MSD_gl_speed = zeros(N5,1);
for t = 1:trials5
    wo = randn(L,1); wo = wo/norm(wo);
    w_acc   = zeros(L,1); w_speed = zeros(L,1);
    xbuf = zeros(L,1);
    gbuf_acc   = zeros(L, N_gl+1);
    gbuf_speed = zeros(L, N_gl+1);
    for n = 1:N5
        xbuf = [randn(); xbuf(1:end-1)];
        b  = (rand() < p5);
        vn = sqrt(sigma_bg2)*randn() + b*sqrt(sigma_imp2)*randn();
        dn = wo.'*xbuf + vn;

        e_acc = dn - w_acc.'*xbuf;
        g_acc = exp(-e_acc^2/(2*sigma_f^2));
        gbuf_acc = [g_acc*e_acc*xbuf, gbuf_acc(:,1:end-1)];
        w_acc = w_acc + mu_gl_acc * (gbuf_acc * c_gl);

        e_sp = dn - w_speed.'*xbuf;
        g_sp = exp(-e_sp^2/(2*sigma_f^2));
        gbuf_speed = [g_sp*e_sp*xbuf, gbuf_speed(:,1:end-1)];
        w_speed = w_speed + mu_gl_speed * (gbuf_speed * c_gl);

        MSD_gl_acc(n)   = MSD_gl_acc(n)   + norm(wo-w_acc)^2;
        MSD_gl_speed(n) = MSD_gl_speed(n) + norm(wo-w_speed)^2;
    end
end
MSD_gl_acc_dB   = 10*log10(MSD_gl_acc/trials5);
MSD_gl_speed_dB = 10*log10(MSD_gl_speed/trials5);
ss_gl_acc   = mean(MSD_gl_acc_dB(end-199:end));
ss_gl_speed = mean(MSD_gl_speed_dB(end-199:end));
it_gl_acc   = find(MSD_gl_acc_dB   <= ss_gl_acc+3,   1, 'first');
it_gl_speed = find(MSD_gl_speed_dB <= ss_gl_speed+3, 1, 'first');
if isempty(it_gl_acc);   it_gl_acc   = N5; end
if isempty(it_gl_speed); it_gl_speed = N5; end

fprintf('[Experiment 5 / Table 5] MCC=%.2f dB (%d it), F-MCC=%.2f dB (%d it)\n', ss_mcc, it_mcc, ss_fmcc, it_fmcc);
fprintf('[Experiment 5 / Table 5] GL-FMCC accuracy-tuned (mu=%.3f): %.2f dB, %d it\n', mu_gl_acc, ss_gl_acc, it_gl_acc);
fprintf('[Experiment 5 / Table 5] GL-FMCC speed-matched  (mu=%.3f): %.2f dB, %d it\n', mu_gl_speed, ss_gl_speed, it_gl_speed);

figure('Position',[100 100 800 500]);
plot(1:N5, MSD_lms_dB, 'r--', 'LineWidth',1.3); hold on;
plot(1:N5, MSD_mcc_dB, 'b--', 'LineWidth',1.3);
plot(1:N5, MSD_gl_acc_dB, 'm-.', 'LineWidth',1.6);
plot(1:N5, MSD_fmcc_dB, 'k-', 'LineWidth',1.6);
grid on; xlabel('Iteration number, n'); ylabel('MSD (dB)');
legend('LMS','MCC','GL-FMCC (accuracy-tuned)','F-MCC (Proposed)','Location','northeast');
title('MSD Learning Curves: F-MCC vs. GL-FMCC baseline (N=5, \mu=0.085), p=0.05');
print('fig5_gl_comparison.png','-dpng','-r300');

% ---- Table 6: robustness sweep of GL-FMCC (accuracy-tuned) across p ----
N5b = 2000; trials5b = 60;
p_list5 = [0.01 0.05 0.10 0.20];
ss_gl_p = zeros(size(p_list5));
for pi5 = 1:length(p_list5)
    p = p_list5(pi5);
    Mgl = zeros(N5b,1);
    for t = 1:trials5b
        wo = randn(L,1); wo = wo/norm(wo);
        w = zeros(L,1); xbuf = zeros(L,1);
        gbuf = zeros(L, N_gl+1);
        for n = 1:N5b
            xbuf = [randn(); xbuf(1:end-1)];
            b  = (rand() < p);
            vn = sqrt(sigma_bg2)*randn() + b*sqrt(sigma_imp2)*randn();
            dn = wo.'*xbuf + vn;
            e = dn - w.'*xbuf;
            g = exp(-e^2/(2*sigma_f^2));
            gbuf = [g*e*xbuf, gbuf(:,1:end-1)];
            w = w + mu_gl_acc * (gbuf * c_gl);
            Mgl(n) = Mgl(n) + norm(wo-w)^2;
        end
    end
    ss_gl_p(pi5) = mean(10*log10(Mgl(end-199:end)/trials5b));
end

fprintf('\n[Experiment 5 / Table 6] Robustness of GL-FMCC (accuracy-tuned) vs p:\n');
fprintf('   p     MCC(dB)    F-MCC(dB)   GL-FMCC(dB)\n');
for pi5 = 1:length(p_list5)
    fprintf('   %.2f  %7.2f    %7.2f     %7.2f\n', p_list5(pi5), ss_mcc3(pi5), ss_fmcc3(pi5), ss_gl_p(pi5));
end

fprintf('\n==================================================\n');
fprintf(' Experiment 5 (GL-FMCC, Bernoulli-Gaussian protocol) completed.\n');
fprintf('==================================================\n');
