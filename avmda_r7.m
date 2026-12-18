function avmda_r7(mode)
% ========================================================================
% AVMDA_R7
%
% Numerical experiments for adaptive variable-metric dual averaging.
%
% MATLAB R2024b + Optimization Toolbox
%
% Usage:
%
%   avmda_r7
%   avmda_r7('all')
%   avmda_r7('verify')
%   avmda_r7('report')
%
% Models:
%
%   CD : Cobb-Douglas fractional optimization
%   F  : Nonsmooth max-affine optimization
%   W  : Nonsmooth nonconvex quasiconvex optimization
%   FR : Rotated max-affine optimization
%
% Methods:
%
%   DA-Iso
%   DA-Fixed
%   AVMDA
%   DA-Full
%   AdaGrad
%
% Main settings:
%
%   delta = 1
%   eta   = 1
%   Kmax  = 1000
%   tol   = 1e-4
%
% Output directory:
%
%   matlab_r7/
%
% ========================================================================

if nargin==0
    mode='all';
end

root=fileparts(mfilename('fullpath'));

out=fullfile(root,'matlab_r7');

if ~isfolder(out)
    mkdir(out);
end

file=fullfile(out,'results.mat');

% ------------------------------------------------------------------------
% Regenerate tables and figures
% ------------------------------------------------------------------------

if strcmp(mode,'report')

    S=load(file);

    report(S.T,S.paths,S.active,out);

    return

end

% ------------------------------------------------------------------------
% Verify saved reference certificates and numerical results
% ------------------------------------------------------------------------

if strcmp(mode,'verify')

    S=load(file);

    verifyAll(S.problems,S.cert,S.T,S.paths);

    return

end

assert(strcmp(mode,'all'));

% ------------------------------------------------------------------------
% Basic parameters
% ------------------------------------------------------------------------

K=1000;

tol=1e-4;

methods={ ...
    'DA-Iso',...
    'DA-Fixed',...
    'AVMDA',...
    'DA-Full',...
    'AdaGrad'};

models={'CD','F','W','FR'};

qpopt=optimoptions('quadprog',...
    'Algorithm','active-set',...
    'Display','off',...
    'OptimalityTolerance',1e-11,...
    'ConstraintTolerance',1e-10,...
    'MaxIterations',2000);

lpopt=optimoptions('linprog',...
    'Display','none');

% ------------------------------------------------------------------------
% Load or generate Cobb-Douglas problem instances
% ------------------------------------------------------------------------

problems=getCD(root);

% ------------------------------------------------------------------------
% Optional use of archived max-affine instances
% ------------------------------------------------------------------------

src=fullfile(root,'data_r7.mat');

fixed=isfile(src);

if fixed

    D=load(src,'F_*');

    disp('Using archived z and R.');

else

    rs=RandStream('mt19937ar',...
        'Seed',20261214);

    rt=RandStream('mt19937ar',...
        'Seed',20261215);

    disp('Using MATLAB-generated z and R.');

end

% ------------------------------------------------------------------------
% Storage
% ------------------------------------------------------------------------

paths=zeros(650,K+1);

active=zeros(650,K+1,'uint16');

rows=cell(650,16);

refs=zeros(30,9);

pack=struct();

count=0;

h=0;

% ========================================================================
% Main experiment loop
% ========================================================================

for n=[10 20 40]

    I=eye(n);

    j=(1:n)';

    % Upper bidiagonal matrix

    A=diag(1+3*j/n) ...
        +diag(.5*ones(n-1,1),1);

    B=[A;-A];

    for rep=1:10

        h=h+1;

        P=problems(h);

        assert(P.n==n && P.instance==rep);

        % ================================================================
        % Step 1. Cobb-Douglas global reference certificate
        % ================================================================

        [u,lam]=candidate(P);

        [L,U,sl]=certificate(P,u,lam);

        % ================================================================
        % Step 2. Generate max-affine problem and orthogonal rotation
        % ================================================================

        pre=sprintf('F_%d_%d_',n,rep);

        if fixed

            z=D.([pre 'z']);

            R=D.([pre 'rotation']);

        else

            if rep==1

                z=j/(n+1);

            else

                z=.1+.8*rand(rs,n,1);

            end

            [R,V]=qr(randn(rt,n,n));

            R=R*diag(sign(diag(V)));

            if det(R)<0
                R(:,1)=-R(:,1);
            end

        end

        z=z(:);

        assert(norm(R'*R-I,'fro')<1e-10 ...
            && det(R)>0);

        assert(all(abs(z)<=1));

        % ================================================================
        % Step 3. Solve the equivalent max-affine LP
        %
        % min t
        %
        % s.t.
        %
        % B*x - t*ones(2*n,1) <= B*z - 1
        %
        % -1 <= x <= 1
        %
        % ================================================================

        [sol,lp,flag]=linprog( ...
            [zeros(n,1);1],...
            [B,-ones(2*n,1)],...
            B*z-1,...
            [],[],...
            [-ones(n,1);-Inf],...
            [ones(n,1);Inf],...
            lpopt);

        assert(flag==1 ...
            && abs(lp-1)<1e-7 ...
            && norm(sol(1:n)-z,inf)<1e-6);

        % ================================================================
        % Save global reference certificates
        % ================================================================

        cert(h)=struct( ...
            'x',u,...
            'lambda',lam,...
            'L',L,...
            'U',U,...
            'z',z,...
            'R',R,...
            'lp',lp,...
            'lpPoint',sol);

        old=NaN;

        if isfield(P,'referenceValue')
            old=P.referenceValue;
        end

        refs(h,:)=[ ...
            n,...
            rep,...
            L,...
            U,...
            U-L,...
            sl,...
            old,...
            U-old,...
            lp];

        % ================================================================
        % Save common problem data
        % ================================================================

        pack.([pre 'z'])=z;

        pack.([pre 'rotation'])=R;

        pre=sprintf('CD_%d_%d_',n,rep);

        for name={'a0','c0','c','B','p','x0'}

            pack.([pre name{1}])=P.(name{1});

        end

        pack.([pre 'raw'])=P.a(:);

        pack.([pre 'x'])=u;

        pack.([pre 'lam'])=lam;

        % ================================================================
        % Step 4. Run four problem families
        % ================================================================

        for b=1:4

            model=models{b};

            switch model

                case 'CD'

                    x0=P.x0(:);

                    M=P.B;

                    C=[-M;I;-I];

                    rhs=[ ...
                        -P.p(:);...
                        10*ones(n,1);...
                        -.1*ones(n,1)];

                    center=[];

                    bounds=[L U];

                otherwise

                    Q=I;

                    if b==4
                        Q=R;
                    end

                    M=B*Q';

                    center=Q*z;

                    x0=zeros(n,1);

                    C=[Q';-Q'];

                    rhs=ones(2*n,1);

                    bounds=[1 1];

            end

            % ============================================================
            % Five algorithms
            % ============================================================

            for m=1:5

                deltas=1;

                % Parameter sensitivity experiment

                if b==1 && n==20 && m==3

                    deltas=[.1 .3 1 3 10 30];

                end

                for delta=deltas

                    count=count+1;

                    [r,path,idx]=oneRun( ...
                        P,b,m,x0,M,C,rhs,center,...
                        bounds,delta,K,tol,qpopt);

                    rows(count,:)=[ ...
                        {model,n,rep,methods{m},delta},...
                        num2cell(r)];

                    paths(count,:)=path;

                    active(count,:)=idx;

                    id=sprintf( ...
                        '%s_%d_%d_%s_%g',...
                        model,n,rep,methods{m},delta);

                    id=strrep( ...
                        strrep(id,'-','_'),'.','p');

                    pack.gap_paths.(id)=path';

                    % Square-root transformation verification

                    if b==2

                        pack.gap_paths.(['G' id(2:end)])...
                            =sqrt(path');

                    end

                end

            end

        end

        fprintf( ...
            'n=%d rep=%d width=%.3e runs=%d\n',...
            n,rep,U-L,count);

    end

end

assert(count==650);

% ========================================================================
% Assemble raw numerical results
% ========================================================================

T=cell2table(rows,...
    'VariableNames',{ ...
    'Model',...
    'n',...
    'Rep',...
    'Method',...
    'Delta',...
    'K',...
    'Seconds',...
    'Gap',...
    'Success',...
    'Cond50',...
    'Violation',...
    'F0',...
    'Best',...
    'Lower',...
    'Upper',...
    'ScaleError'});

pack.CD_refs=refs(:,1:4);

% ------------------------------------------------------------------------
% Save compatible MATLAB data package
% ------------------------------------------------------------------------

save(fullfile(out,'data_r7.mat'),...
    '-struct','pack','-v7');

save(file,...
    'problems',...
    'cert',...
    'T',...
    'paths',...
    'active',...
    'refs',...
    'K',...
    'tol',...
    '-v7');

% ------------------------------------------------------------------------
% Export raw results
% ------------------------------------------------------------------------

writetable(T,fullfile(out,'runs.csv'));

% ------------------------------------------------------------------------
% Export reference values with full double precision
% ------------------------------------------------------------------------

fid=fopen(fullfile(out,'references.csv'),'w');

assert(fid>=0);

fprintf(fid,...
    'n,rep,lower,upper,width,minSlack,oldRef,change,LP\n');

fprintf(fid,...
    '%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',...
    refs');

fclose(fid);

% ------------------------------------------------------------------------
% Verify certificates and produce reports
% ------------------------------------------------------------------------

verifyAll(problems,cert,T,paths);

report(T,paths,active,out);

end


% ========================================================================
% FUNCTION 1
% Load original V4 instances or regenerate them
% ========================================================================

function P=getCD(root)

f=fullfile(root,'all_problem_instances.mat');

if ~isfile(f)

    f=fullfile(root,...
        'avmda_results_v4',...
        'all_problem_instances.mat');

end

if isfile(f)

    S=load(f,'problemInstances');

    P=S.problemInstances(:);

    [~,ix]=sortrows( ...
        [[P.n]' [P.instance]']);

    P=P(ix);

    assert(numel(P)==30);

    disp('Using archived Cobb-Douglas instances.');

    return

end

warning( ...
    'No V4 archive. Rebuilding inputs from the V4 sampling order.');

s=RandStream('mt19937ar',...
    'Seed',20261210);

h=0;

for n=[10 20 40]

    for rep=1:10

        h=h+1;

        a=max(rand(s,n,1),1e-8);

        a0=.001+9.999*rand(s);

        c=.001+9.999*rand(s,n,1);

        c0=.001+9.999*rand(s);

        B=max(rand(s,2*n,n),1e-8);

        x0=1+2*rand(s,n,1);

        p=(.4+.4*rand(s,2*n,1))...
            .*min(B*x0,n/2);

        P(h)=struct( ...
            'n',n,...
            'instance',rep,...
            'a',a/sum(a),...
            'a0',a0,...
            'c',c,...
            'c0',c0,...
            'B',B,...
            'x0',x0,...
            'p',p);

        % V4 consumed five additional random SQP starts.

        rand(s,n,5);

    end

end

end


% ========================================================================
% FUNCTION 2
% Candidate solution for Cobb-Douglas optimization
%
% First solve the box-constrained fractional problem.
%
% If a linear constraint is active, use a scalar dual multiplier.
%
% A general SQP + active-set Newton fallback is provided.
% ========================================================================

function [u,lam]=candidate(P)

a=P.a(:)/sum(P.a);

c=P.c(:);

B=P.B;

p=P.p(:);

lam=zeros(size(p));

% ------------------------------------------------------------------------
% Box-constrained reference solution
% ------------------------------------------------------------------------

u=boxpoint(a,c,P.c0);

[m,j]=min(B*u-p);

if m>1e-11
    return
end

% ------------------------------------------------------------------------
% Single active linear constraint
% ------------------------------------------------------------------------

b=B(j,:)';

lo=0;

hi=.999*min(c./b);

for k=1:65

    mu=(lo+hi)/2;

    y=boxpoint( ...
        a,...
        c-mu*b,...
        P.c0+mu*p(j));

    if b'*y>=p(j)+1e-12

        hi=mu;

    else

        lo=mu;

    end

end

u=boxpoint( ...
    a,...
    c-hi*b,...
    P.c0+hi*p(j));

lam(j)=hi/(c'*u+P.c0);

if min(B*u-p)>1e-13
    return
end

% ------------------------------------------------------------------------
% General fallback
% ------------------------------------------------------------------------

opt=optimoptions('fmincon',...
    'Algorithm','sqp',...
    'Display','off',...
    'SpecifyObjectiveGradient',true,...
    'OptimalityTolerance',1e-12,...
    'ConstraintTolerance',1e-12,...
    'MaxIterations',3000);

[u,~,flag,~,mult]=fmincon( ...
    @(x) logcost(x,a,c,P.c0),...
    P.x0(:),...
    -B,...
    -p,...
    [],[],...
    .1*ones(size(a)),...
    10*ones(size(a)),...
    [],...
    opt);

assert(flag>0);

lam=max(0,mult.ineqlin);

% Identify free variables and active linear constraints

I=find(u>.100001 & u<9.999999);

J=find(B*u-p<1e-6);

u(u<=.100001)=.1;

u(u>=9.999999)=10;

lam(setdiff(1:numel(p),J))=0;

% ------------------------------------------------------------------------
% Newton refinement of first-order conditions
% ------------------------------------------------------------------------

for k=1:10

    D=c'*u+P.c0;

    H=diag(a./u.^2)-(c*c')/D^2;

    g=c/D-a./u-B'*lam;

    K=[ ...
        H(I,I),-B(J,I)';...
        B(J,I),zeros(numel(J))];

    step=K\[g(I);B(J,:)*u-p(J)];

    u(I)=u(I)-step(1:numel(I));

    lam(J)=lam(J)-step(numel(I)+1:end);

end

lam=max(lam,0);

u(I)=u(I)+2e-13;

end


% ========================================================================
% FUNCTION 3
% Logarithmic objective and gradient
% ========================================================================

function [f,g]=logcost(x,a,c,c0)

D=c'*x+c0;

f=log(D)-a'*log(x);

g=c/D-a./x;

end


% ========================================================================
% FUNCTION 4
% Solve the box-constrained fractional problem
%
% u_j(t) = min(10,max(0.1,t*a_j/c_j))
%
% t = c'*u(t)+c0
% ========================================================================

function u=boxpoint(a,c,c0)

lo=0;

hi=10*sum(c)+c0+1;

for k=1:65

    t=(lo+hi)/2;

    u=min(10,max(.1,t*a./c));

    if t>c'*u+c0

        hi=t;

    else

        lo=t;

    end

end

end


% ========================================================================
% FUNCTION 5
% Global optimality certificate for Cobb-Douglas optimization
%
% All interval quantities are stored as two-column arrays:
%
%   column 1 : lower bound
%   column 2 : upper bound
%
% The elementary operations below enlarge the floating-point bounds.
%
% The analytical logarithm and exponential remainder bounds avoid
% assuming correctly rounded built-in logarithm and exponential functions.
% ========================================================================

function [L,U,slack]=certificate(P,u,lam)

a=P.a(:);

c=P.c(:);

B=P.B;

p=P.p(:);

assert(all(a>0) ...
    && all(c>0) ...
    && P.a0>0 ...
    && P.c0>0);

assert(all(B(:)>0) ...
    && all(u>=.1 & u<=10) ...
    && all(lam>=0));

% ------------------------------------------------------------------------
% 1. Verify primal feasibility
% ------------------------------------------------------------------------

r=subi( ...
    mvi(B,pt(u)),...
    pt(p));

slack=min(r(:,1));

assert(slack>=0,...
    'Cannot prove primal feasibility.');

% ------------------------------------------------------------------------
% 2. Normalize the stored exponent vector with interval arithmetic
% ------------------------------------------------------------------------

S=mvi(ones(1,numel(a)),pt(a));

A=divi(pt(a),S);

% ------------------------------------------------------------------------
% 3. Compute denominator and global denominator lower bound
% ------------------------------------------------------------------------

D=addi( ...
    mvi(c',pt(u)),...
    pt(P.c0));

ell=.1-eps(.1);

Dmin=addi( ...
    mvi(c',pt(ell*ones(size(a)))),...
    pt(P.c0));

% ------------------------------------------------------------------------
% 4. Compute h = a./u - c/D + B'*lambda
% ------------------------------------------------------------------------

h=addi( ...
    subi( ...
        divi(A,pt(u)),...
        divi(pt(c),D)),...
    mvi(B',pt(lam)));

% ------------------------------------------------------------------------
% 5. Compute the global affine upper-bound residual
%
% E = lambda'*(B*u-p)
%     + sum_j max{h_j*(ell-u_j),h_j*(10-u_j)}
% ------------------------------------------------------------------------

v=muli( ...
    h,...
    subi(pt(ell),pt(u)));

w=muli( ...
    h,...
    subi(pt(10),pt(u)));

E=addi( ...
    mvi(lam',r),...
    mvi(ones(1,numel(a)),...
    pt(max(0,max(v(:,2),w(:,2))))));

% ------------------------------------------------------------------------
% 6. Enclose log(u)
%
% log(u) = 2*(z+z^3/3+z^5/5+...)
%
% z = (u-1)/(u+1)
%
% For 0.1 <= u <= 10, |z| < 0.82.
% ------------------------------------------------------------------------

z=divi( ...
    subi(pt(u),pt(1)),...
    addi(pt(u),pt(1)));

assert(max(abs(z(:)))<.82);

z2=muli(z,z);

y=pt(0);

for k=119:-1:0

    y=addi( ...
        divi(pt(1),pt(2*k+1)),...
        muli(z2,y));

end

% The absolute series remainder is below 1e-21.

logu=addi( ...
    muli(pt(2),muli(z,y)),...
    [-1e-21,1e-21]);

% ------------------------------------------------------------------------
% 7. Compute q = sum_j a_j*log(u_j)
% ------------------------------------------------------------------------

q=mvi( ...
    ones(1,numel(a)),...
    muli(A,logu));

assert(max(abs(q))<3);

% ------------------------------------------------------------------------
% 8. Enclose exp(q) by a degree-40 Taylor polynomial
%
% Remainder <= exp(3)*3^41/41! < 1e-27.
% ------------------------------------------------------------------------

y=pt(1);

for k=40:-1:1

    y=addi( ...
        pt(1),...
        divi(muli(q,y),pt(k)));

end

N=muli( ...
    pt(P.a0),...
    addi(y,[-1e-27,1e-27]));

% ------------------------------------------------------------------------
% 9. Correct the normalization error of stored exponents
%
% 10^abs(sum(a)-1) <= 1+6*abs(sum(a)-1)
%
% for the small errors considered here.
% ------------------------------------------------------------------------

e=max(abs(subi(S,pt(1))));

assert(e<1e-6);

beta=addi( ...
    pt(1),...
    muli(pt(6),pt(e)));

% ------------------------------------------------------------------------
% 10. Construct lower and upper global bounds
%
% rho = P(u)/D(u)
%
% -rho-P(u)*E/Dmin <= fstar <= -rho
%
% with normalization correction beta.
% ------------------------------------------------------------------------

R=divi(N,D);

T=muli( ...
    beta,...
    addi(R,divi(muli(N,E),Dmin)));

V=divi(R,beta);

L=-T(2);

U=-V(1);

% ------------------------------------------------------------------------
% 11. Certificate validation
% ------------------------------------------------------------------------

assert(isfinite(L) ...
    && isfinite(U) ...
    && L<=U ...
    && U<0 ...
    && U-L<1e-10,...
    'Certificate too wide. Check active constraints.');

end


% ========================================================================
% FUNCTION 6
% Elementary interval arithmetic
% ========================================================================

function x=pt(v)

x=[v(:),v(:)];

end


function y=out(lo,hi)

y=[lo-eps(lo),hi+eps(hi)];

end


function y=addi(x,z)

y=out( ...
    x(:,1)+z(:,1),...
    x(:,2)+z(:,2));

end


function y=subi(x,z)

y=out( ...
    x(:,1)-z(:,2),...
    x(:,2)-z(:,1));

end


function y=muli(x,z)

v=[ ...
    x(:,1).*z(:,1),...
    x(:,1).*z(:,2),...
    x(:,2).*z(:,1),...
    x(:,2).*z(:,2)];

y=out( ...
    min(v,[],2),...
    max(v,[],2));

end


function y=divi(x,z)

assert(all(z(:,1)>0));

y=muli( ...
    x,...
    out(1./z(:,2),1./z(:,1)));

end


function y=mvi(M,x)

y=pt(zeros(size(M,1),1));

for j=1:size(M,2)

    y=addi( ...
        y,...
        muli(pt(M(:,j)),x(j,:)));

end

end


% ========================================================================
% FUNCTION 7
% Run one algorithm on one problem instance
%
% Algorithm index:
%
%   m=1 DA-Iso
%   m=2 DA-Fixed
%   m=3 AVMDA
%   m=4 DA-Full
%   m=5 AdaGrad
%
% Model index:
%
%   b=1 Cobb-Douglas
%   b=2 Max-affine
%   b=3 Nonconvex quasiconvex
%   b=4 Rotated max-affine
% ========================================================================

function [r,path,idx]=oneRun( ...
    P,b,m,x0,B,C,rhs,z,bounds,delta,K,tol,opt)

n=numel(x0);

% ------------------------------------------------------------------------
% Initialization
% ------------------------------------------------------------------------

x=x0;

s=zeros(n,1);

E=s;

G=delta^2*eye(n);

% Fixed diagonal metric

d=sqrt(sum(B.^2,1))';

d=d/sqrt(mean(d.^2));

% Odd branch indices for the nonconvex model

odd=mod((1:2*n)',2)==1;

% Reference interval

L=bounds(1);

U=bounds(2);

% Storage

path=zeros(1,K+1);

idx=zeros(1,K+1,'uint16');

best=inf;

cond50=NaN;

vio=0;

err=0;

timer=tic;

% ========================================================================
% Main iteration
% ========================================================================

for k=0:K

    % --------------------------------------------------------------------
    % Objective and quasi-subgradient
    % --------------------------------------------------------------------

    if b==1

        % Cobb-Douglas objective

        den=P.c(:)'*x+P.c0;

        f=-P.a0*exp(P.a(:)'*log(x))/den;

        g=f*(P.a(:)./x-P.c(:)/den);

    else

        % Max-affine residuals

        v=B*(x-z);

        % Nonconvex quasiconvex transformation

        if b==3

            v(odd)=min( ...
                v(odd),...
                v(odd)/4+3/80);

        end

        % MATLAB max returns the first active branch.

        [vmax,i]=max(v);

        idx(k+1)=i;

        f=1+vmax;

        g=B(i,:)';

    end

    % --------------------------------------------------------------------
    % Initial objective and initial gradient norm
    % --------------------------------------------------------------------

    if k==0

        f0=f;

        gn=norm(g);

    end

    % --------------------------------------------------------------------
    % Historical best objective value
    % --------------------------------------------------------------------

    best=min(best,f);

    % --------------------------------------------------------------------
    % Reference gap calculated with both certificate endpoints
    % --------------------------------------------------------------------

    gap=max(best-U,0)/max(abs(f0-U),1e-12);

    gapL=max(best-L,0)/max(abs(f0-L),1e-12);

    assert((gap<=tol)==(gapL<=tol),...
        'Ambiguous stopping decision.');

    path(k+1)=gap;

    % --------------------------------------------------------------------
    % Stopping criterion
    % --------------------------------------------------------------------

    if gap<=tol || k==K

        break

    end

    assert(norm(g)>0 && isfinite(norm(g)));

    % --------------------------------------------------------------------
    % Gradient normalization
    % --------------------------------------------------------------------

    if m==5

        % AdaGrad keeps relative gradient magnitude

        q=g/gn;

    else

        % Normalized quasi-subgradient

        q=g/norm(g);

    end

    % --------------------------------------------------------------------
    % Dual accumulation
    % --------------------------------------------------------------------

    s=s+q;

    E=E+q.^2;

    t=k+1;

    % --------------------------------------------------------------------
    % Construct the metric
    % --------------------------------------------------------------------

    switch m

        case 1

            % DA-Iso

            h=sqrt(delta^2+t/n)*ones(n,1);

        case 2

            % DA-Fixed

            h=sqrt(delta^2+t/n)*d;

        case 3

            % AVMDA

            h=sqrt(delta^2+E);

        case 4

            % DA-Full

            G=G+q*q';

            [V,D]=eig((G+G')/2);

            h=sqrt(max(diag(D),delta^2));

            H=V*diag(h)*V';

            H=(H+H')/2;

        case 5

            % Scale-normalized AdaGrad

            h=delta+sqrt(E);

            h=h*sqrt((n*delta^2+t)/(h'*h));

    end

    if m~=4

        H=diag(h);

    end

    % --------------------------------------------------------------------
    % Verify common Frobenius norm scale
    % --------------------------------------------------------------------

    err=max( ...
        err,...
        abs(norm(H,'fro')/sqrt(n*delta^2+t)-1));

    % --------------------------------------------------------------------
    % Condition number at iteration 50
    % --------------------------------------------------------------------

    if t==50

        cond50=max(h)/min(h);

    end

    % --------------------------------------------------------------------
    % Solve the primal regularized subproblem
    %
    % min 0.5*x'*H*x + (s-H*x0)'*x
    %
    % s.t. C*x <= rhs
    %
    % eta = 1
    % --------------------------------------------------------------------

% ========================================================================
% Robust primal update
% ========================================================================

if (b==2 || b==3) && m~=4

    % Explicit projection for box-constrained diagonal metrics

    x=min(1,max(-1,x0-s./h));

else

    % Robust QP solver with fallback and KKT verification

    x=qpGuard( ...
        H,...
        s,...
        C,...
        rhs,...
        x0,...
        x,...
        opt,...
        P,...
        b,...
        m,...
        delta,...
        t);

end

    % --------------------------------------------------------------------
    % Feasibility and metric validation
    % --------------------------------------------------------------------

    vio=max(vio,max(C*x-rhs));

    assert(vio<1e-8 && err<1e-9);

end

% ========================================================================
% Save results
% ========================================================================

sec=toc(timer);

% Fill the tail of early-stopped trajectories

path(k+2:end)=gap;

r=[ ...
    k,...
    sec,...
    gap,...
    double(gap<=tol),...
    cond50,...
    vio,...
    f0,...
    best,...
    L,...
    U,...
    err];

end


% ========================================================================
% FUNCTION 8
% Verify reference certificates, LP solutions, stopping rules and paths
% ========================================================================

function verifyAll(P,cert,T,paths)

assert(numel(P)==30 && height(T)==650);

% ------------------------------------------------------------------------
% Verify historical best gaps
% ------------------------------------------------------------------------

assert(all(paths(:,1)==1) ...
    && all(all(diff(paths,1,2)<=0)));

assert(all(abs(paths(:,end)-T.Gap)<1e-12));

assert(all(T.Success==(T.Gap<=1e-4)));

assert(all(T.Violation<1e-8 ...
    & T.ScaleError<1e-9));

% ------------------------------------------------------------------------
% Verify certificates for each instance
% ------------------------------------------------------------------------

for k=1:30

    p=P(k);

    v=cert(k);

    n=p.n;

    [L,U]=certificate(p,v.x,v.lambda);

    assert(v.L<=L ...
        && v.U>=U ...
        && v.U-v.L<1e-10);

    rows=T.n==n ...
        & T.Rep==p.instance ...
        & strcmp(T.Model,'CD');

    assert(any(rows) ...
        && all(T.Upper(rows)==v.U ...
        & T.Lower(rows)==v.L));

    % --------------------------------------------------------------------
    % Verify analytical max-affine reference and numerical LP solution
    % --------------------------------------------------------------------

    A=diag(1+3*(1:n)'/n) ...
        +diag(.5*ones(n-1,1),1);

    B=[A;-A];

    z=v.z;

    x=v.lpPoint(1:n);

    assert(all(abs(z)<=1) ...
        && all(abs(x)<=1+1e-7));

    assert(abs(v.lp-1)<1e-7 ...
        && max(1+B*(x-z))<=v.lp+1e-7);

    % Verify orthogonality

    assert(norm(v.R'*v.R-eye(n),'fro')<1e-10);

end

% ------------------------------------------------------------------------
% Verify stopping rules for all runs
% ------------------------------------------------------------------------

for i=1:height(T)

    h=paths(i,:);

    k=T.K(i);

    assert(all(h(1:k)>1e-4) ...
        && all(h(k+1:end)==h(end)));

    assert(k==1000 || T.Success(i)==1);

    F=T.Upper(i) ...
        +h*(T.F0(i)-T.Upper(i));

    g=max(F-T.Lower(i),0) ...
        /max(T.F0(i)-T.Lower(i),1e-12);

    assert(all((h<=1e-4)==(g<=1e-4)));

end

fprintf( ...
    'Verified: 30 CD intervals, 30 LPs, 650 runs. Max width %.4e\n',...
    max([cert.U]-[cert.L]));

end


% ========================================================================
% FUNCTION 9
% Statistical summaries and publication figures
% ========================================================================

function report(T,paths,active,out)

models={'CD','F','W','FR'};

methods={ ...
    'DA-Iso',...
    'DA-Fixed',...
    'AVMDA',...
    'DA-Full',...
    'AdaGrad'};

dims=[10 20 40];

deltas=[.1 .3 1 3 10 30];

names={ ...
    'fig_cobb_douglas_all_dimensions',...
    'fig_max_affine',...
    'fig_nonconvex',...
    'fig_rotated',...
    'fig_delta_sensitivity'};

% ------------------------------------------------------------------------
% Figure appearance
% ------------------------------------------------------------------------

C=lines(6);

C(3,:)=[.05 .35 .85];

C(1,:)=[.29 .32 .36];

C(2,:)=[.87 .43 .04];

styles={'--','-.','-',':','--','-.'};

marks={'o','^','s','d','v','+'};

summary={};

medianPaths=[];

% ========================================================================
% Generate five figures
% ========================================================================

for b=1:5

    isDelta=b==5;

    if isDelta

        ns=20;

        labels=arrayfun( ...
            @(v) ['\delta=' num2str(v)],...
            deltas,...
            'UniformOutput',false);

        fig=figure( ...
            'Visible','off',...
            'Color','w',...
            'Position',[80 80 870 415]);

    else

        ns=dims;

        labels=methods;

        fig=figure( ...
            'Visible','off',...
            'Color','w',...
            'Position',[80 80 1320 460]);

    end

    tl=tiledlayout( ...
        fig,...
        1,...
        numel(ns),...
        'Padding','compact',...
        'TileSpacing','compact');

    for n=ns

        ax=nexttile(tl);

        hold(ax,'on');

        handles=gobjects(numel(labels),1);

        % ----------------------------------------------------------------
        % Assemble medians for each algorithm or delta
        % ----------------------------------------------------------------

        for j=1:numel(labels)

            if isDelta

                model='CD';

                method='AVMDA';

                delta=deltas(j);

            else

                model=models{b};

                method=methods{j};

                delta=1;

            end

            ii=find( ...
                strcmp(T.Model,model) ...
                & T.n==n ...
                & strcmp(T.Method,method) ...
                & T.Delta==delta);

            assert(numel(ii)==10);

            % Pointwise median trajectory

            med=median(paths(ii,:),1);

            % ------------------------------------------------------------
            % Statistical summary
            % ------------------------------------------------------------

            if ~isDelta || delta~=1

                summary(end+1,:)=[ ...
                    {model,n,method,delta,numel(ii),...
                    mean(T.Success(ii))},...
                    num2cell([ ...
                    q3(T.K(ii)),...
                    q3(1000*T.Seconds(ii)),...
                    q3(T.Gap(ii)),...
                    q3(T.Cond50(ii))])];

                medianPaths(end+1,:)=med;

            end

            % ------------------------------------------------------------
            % Plot median trajectory
            % ------------------------------------------------------------

            handles(j)=plot( ...
                ax,...
                0:1000,...
                max(med,1e-16),...
                'Color',C(j,:),...
                'LineStyle',styles{j},...
                'LineWidth',1.6,...
                'Marker',marks{j},...
                'MarkerSize',5,...
                'MarkerIndices',30*j:220:1001);

        end

        % ----------------------------------------------------------------
        % Axis settings
        % ----------------------------------------------------------------

        set(ax,...
            'YScale','log',...
            'FontSize',11);

        grid(ax,'on');

        box(ax,'on');

        xlim(ax,[0 1000]);

        xlabel(ax,'迭代次数','FontName','SimSun');

        ylabel(ax,'最优目标相对间隙中位数','FontName','SimSun');

        title(ax,sprintf('n = %d',n));

        yline(ax,...
            1e-4,...
            'k:',...
            'HandleVisibility','off');

    end

    % --------------------------------------------------------------------
    % Shared legend
    % --------------------------------------------------------------------

    lg=legend( ...
        ax,...
        handles,...
        labels,...
        'Orientation','horizontal',...
        'Interpreter','tex');

    lg.Layout.Tile='north';

    base=fullfile(out,names{b});

    % --------------------------------------------------------------------
    % Export publication figures
    % --------------------------------------------------------------------

    exportgraphics( ...
        fig,...
        [base '.pdf'],...
        'ContentType','vector');

    exportgraphics( ...
        fig,...
        [base '.png'],...
        'Resolution',300);

    print( ...
        fig,...
        [base '.eps'],...
        '-depsc',...
        '-painters');

    savefig(fig,[base '.fig']);

    close(fig);

end

% ========================================================================
% Statistical summary table
% ========================================================================

S=cell2table( ...
    summary,...
    'VariableNames',{ ...
    'Model',...
    'n',...
    'Method',...
    'Delta',...
    'N',...
    'SuccessRate',...
    'K25',...
    'K50',...
    'K75',...
    'ms25',...
    'ms50',...
    'ms75',...
    'Gap25',...
    'Gap50',...
    'Gap75',...
    'Cond25',...
    'Cond50',...
    'Cond75'});

writetable( ...
    S,...
    fullfile(out,'summary.csv'));

writematrix( ...
    [(0:1000)' medianPaths'],...
    fullfile(out,'median_curves.csv'));

% ========================================================================
% Paired comparisons
% ========================================================================

pairs={};

rotations={};

changes={};

for n=dims

    for m=1:5

        ix=@(tag) find( ...
            T.n==n ...
            & strcmp(T.Model,tag) ...
            & strcmp(T.Method,methods{m}) ...
            & T.Delta==1);

        f=ix('F');

        w=ix('W');

        r=ix('FR');

        assert(isequal( ...
            T.Rep(f),...
            T.Rep(w),...
            T.Rep(r)));

        % ----------------------------------------------------------------
        % Rotation sensitivity
        %
        % ratio = gap_rotated / gap_original
        % ----------------------------------------------------------------

        ratio=T.Gap(r)./T.Gap(f);

        rotations(end+1,:)=[ ...
            {n,methods{m}},...
            num2cell(q3(ratio))];

        % ----------------------------------------------------------------
        % Compare active branch sequences
        % ----------------------------------------------------------------

        for j=1:numel(f)

            k=min(T.K(f(j)),T.K(w(j)))+1;

            diffidx=find( ...
                active(f(j),1:k) ...
                ~=active(w(j),1:k));

            first=NaN;

            if ~isempty(diffidx)

                first=diffidx(1)-1;

            end

            changes(end+1,:)={ ...
                n,...
                T.Rep(f(j)),...
                methods{m},...
                first,...
                numel(diffidx),...
                ratio(j)};

        end

        % ----------------------------------------------------------------
        % AVMDA versus the other four methods
        % ----------------------------------------------------------------

        if m==3
            continue
        end

        for b=2:3

            idx=ix(models{b});

            av=find( ...
                T.n==n ...
                & strcmp(T.Model,models{b}) ...
                & strcmp(T.Method,'AVMDA') ...
                & T.Delta==1);

            assert(isequal( ...
                T.Rep(av),...
                T.Rep(idx)));

            x=T.Gap(av);

            y=T.Gap(idx);

            pairs(end+1,:)={ ...
                models{b},...
                n,...
                methods{m},...
                sum(x<y),...
                sum(x==y),...
                sum(x>y),...
                median(x./y)};

        end

    end

end

% ========================================================================
% Export paired comparison statistics
% ========================================================================

W=cell2table( ...
    pairs,...
    'VariableNames',{ ...
    'Model',...
    'n',...
    'Competitor',...
    'AVMDAWins',...
    'Ties',...
    'AVMDALosses',...
    'MedianRatio'});

R=cell2table( ...
    rotations,...
    'VariableNames',{ ...
    'n',...
    'Method',...
    'Ratio25',...
    'Ratio50',...
    'Ratio75'});

H=cell2table( ...
    changes,...
    'VariableNames',{ ...
    'n',...
    'Rep',...
    'Method',...
    'FirstBranchDifference',...
    'DifferentCount',...
    'RotationRatio'});

writetable(W,...
    fullfile(out,'paired.csv'));

writetable(R,...
    fullfile(out,'rotation.csv'));

writetable(H,...
    fullfile(out,'branches.csv'));

% ------------------------------------------------------------------------
% Generate LaTeX tables
% ------------------------------------------------------------------------

writeTex(S,R,out);

% ------------------------------------------------------------------------
% Display principal statistical results
% ------------------------------------------------------------------------

disp(S(:,{ ...
    'Model',...
    'n',...
    'Method',...
    'Delta',...
    'K50',...
    'ms50',...
    'Gap50',...
    'SuccessRate'}));

end


% ========================================================================
% FUNCTION 10
% Compute quartiles using linear interpolation
%
% Q1     : 25th percentile
% Median : 50th percentile
% Q3     : 75th percentile
%
% Compatible with NumPy's default linear quantile convention.
% ========================================================================

function z=q3(x)

x=sort(x(isfinite(x)));

if isempty(x)

    z=nan(1,3);

    return

end

x=x(:)';

t=1+(numel(x)-1)*[.25 .50 .75];

i=floor(t);

j=ceil(t);

z=x(i)+(t-i).*(x(j)-x(i));

end


% ========================================================================
% FUNCTION 11
% Automatically generate LaTeX tables
%
% Required LaTeX packages:
%
%   \usepackage{booktabs}
%   \usepackage{graphicx}
%
% ========================================================================

function writeTex(S,R,out)

fid=fopen( ...
    fullfile(out,'tables.tex'),...
    'w',...
    'n',...
    'UTF-8');

assert(fid>=0);

guard=onCleanup(@() fclose(fid));

line=@(s) fprintf(fid,'%s\n',s);

names={'CD','F','W','FR','Delta'};

% ========================================================================
% Tables for four models and delta sensitivity
% ========================================================================

for b=1:5

    if b==5

        z=strcmp(S.Model,'CD') ...
            & S.n==20 ...
            & strcmp(S.Method,'AVMDA');

        A=sortrows(S(z,:),'Delta');

    else

        A=S( ...
            strcmp(S.Model,names{b}) ...
            & S.Delta==1,:);

    end

    line('\begin{table}[htbp]\centering\small');

    line(['\caption{' names{b} ' 实验结果}']);

    line('\resizebox{\linewidth}{!}{\begin{tabular}{rlrrrrrrr}');

    line('\toprule');

    line(['$n$ & 方法 & $\delta$ & 步数 & ms & 间隙 & ' ...
        '$[Q_1,Q_3]$ & 成功率 & $\kappa_{50}$\\']);

    line('\midrule');

    for j=1:height(A)

        txt=sprintf( ...
            '%d & %s & %g & %g & %.2f & %.3g & [%.3g,%.3g] & %.0f',...
            A.n(j),...
            char(string(A.Method(j))),...
            A.Delta(j),...
            A.K50(j),...
            A.ms50(j),...
            A.Gap50(j),...
            A.Gap25(j),...
            A.Gap75(j),...
            100*A.SuccessRate(j));

        line([ ...
            txt,...
            '\% & ',...
            sprintf('%.3g',A.Cond50(j)),...
            '\\']);

    end

    line('\bottomrule\end{tabular}}\end{table}');

end

% ========================================================================
% Rotation sensitivity table
% ========================================================================

line('\begin{table}[htbp]\centering\small\caption{旋转前后间隙比}');

line('\begin{tabular}{rlrrr}\toprule');

line('$n$ & 方法 & $Q_1$ & 中位数 & $Q_3$\\\midrule');

for j=1:height(R)

    line([sprintf( ...
        '%d & %s & %.3f & %.3f & %.3f',...
        R.n(j),...
        char(string(R.Method(j))),...
        R.Ratio25(j),...
        R.Ratio50(j),...
        R.Ratio75(j)),...
        '\\']);

end

line('\bottomrule\end{tabular}\end{table}');

end

% ========================================================================
% FUNCTION 12
% Robust quadratic programming solver
%
% Problem:
%
%   min  0.5*x'*H*x + f'*x
%
%   s.t. C*x <= rhs
%
% where
%
%   f = s-H*x0
%
% Strategy:
%
%   1. MATLAB quadprog
%   2. Feasible active-set fallback
%   3. KKT verification
%   4. Diagnostic data export if both approaches fail
%
% ========================================================================

function y=qpGuard(H,s,C,rhs,x0,x,opt,P,b,m,delta,t)

% ------------------------------------------------------------------------
% Linear objective coefficient
% ------------------------------------------------------------------------

f=s-H*x0;

% ------------------------------------------------------------------------
% Step 1. Original MATLAB quadratic programming solver
% ------------------------------------------------------------------------

[y,~,flag,info]=quadprog( ...
    H,...
    f,...
    C,...
    rhs,...
    [],[],[],[],...
    x,...
    opt);

% ------------------------------------------------------------------------
% Check the numerical solution
% ------------------------------------------------------------------------

if flag>0 ...
        && numel(y)==numel(x) ...
        && all(isfinite(y)) ...
        && max(C*y-rhs)<1e-8

    return

end

% ------------------------------------------------------------------------
% Step 2. Print detailed diagnostic information
% ------------------------------------------------------------------------

names={ ...
    'DA-Iso',...
    'DA-Fixed',...
    'AVMDA',...
    'DA-Full',...
    'AdaGrad'};

models={ ...
    'CD',...
    'F',...
    'W',...
    'FR'};

tag=sprintf( ...
    '%s n=%d rep=%d %s delta=%g k=%d',...
    models{b},...
    numel(x),...
    P.instance,...
    names{m},...
    delta,...
    t);

warning( ...
    'AVMDA:QP',...
    '%s exitflag=%d. %s',...
    tag,...
    flag,...
    info.message);

% ------------------------------------------------------------------------
% Step 3. Feasible active-set fallback
%
% Start from the original feasible point x0.
% ------------------------------------------------------------------------

y=x0;

assert(max(C*y-rhs)<=1e-10,...
    'Invalid starting point: %s',...
    tag);

% ------------------------------------------------------------------------
% Unconstrained minimizer
%
% H*z + f = 0
%
% z = x0 - H\s
% ------------------------------------------------------------------------

z=x0-H\s;

% ------------------------------------------------------------------------
% Initialize the working set
% ------------------------------------------------------------------------

W=[];

% ------------------------------------------------------------------------
% Maximum number of active-set iterations
% ------------------------------------------------------------------------

for iter=1:10*(size(C,1)+numel(x))

    % ====================================================================
    % Step 3.1
    % Solve equality-constrained quadratic programming subproblem
    % ====================================================================

    if isempty(W)

        v=z;

        lam=[];

    else

        % Active constraint matrix

        A=C(W,:);

        % V = H^{-1} A'

        V=H\A';

        % Schur complement matrix

        M=A*V;

        % Check numerical independence

        if rcond(M)<1e-13

            break

        end

        % Lagrange multipliers

        lam=M\(A*z-rhs(W));

        % Equality-constrained solution

        v=z-V*lam;

    end

    % ====================================================================
    % Step 3.2
    % Check feasibility of the candidate solution
    % ====================================================================

    viol=C*v-rhs;

    % Exclude current active constraints

    viol(W)=-Inf;

    % Violated inactive constraints

    J=find(viol>1e-10);

    % ====================================================================
    % Step 3.3
    % Add a blocking constraint
    % ====================================================================

    if ~isempty(J)

        % Current slack

        slack=max(0,rhs(J)-C(J,:)*y);

        % Maximum feasible step length

        [a,j]=min( ...
            slack./(slack+viol(J)));

        % Feasible primal update

        y=y+a*(v-y);

        % Add blocking constraint to working set

        W=[W(:);J(j)];

        continue

    end

    % ====================================================================
    % Step 3.4
    % Check dual feasibility
    % ====================================================================

    y=v;

    [low,j]=min(lam);

    if ~isempty(j) && low < -1e-10

        % Remove constraint with negative multiplier

        W(j)=[];

        continue

    end

    % ====================================================================
    % Step 3.5
    % KKT optimality verification
    % ====================================================================

    mu=zeros(size(rhs));

    if ~isempty(W)

        mu(W)=max(lam,0);

    end

    % Primal constraint residual

    res=C*y-rhs;

    % Check:
    %
    % 1. Finite solution
    % 2. Primal feasibility
    % 3. Stationarity
    % 4. Complementary slackness

    if all(isfinite(y)) ...
            && max(res)<1e-8 ...
            && norm(H*y+f+C'*mu,inf)<1e-8 ...
            && norm(mu.*res,inf)<1e-8

        return

    end

    break

end

% ------------------------------------------------------------------------
% Step 4. Save diagnostic information if the fallback also fails
% ------------------------------------------------------------------------

save('avmda_qp_failure.mat',...
    'H',...
    'f',...
    'C',...
    'rhs',...
    'x0',...
    'x',...
    'tag',...
    'flag',...
    'info');

error( ...
    'AVMDA:QPFailed',...
    '%s exitflag=%d. See avmda_qp_failure.mat',...
    tag,...
    flag);

end