function [W, obj] = BMLE(X, Y, para)
X=full(double(X)); Y=full(double(Y)); [n,d]=size(X); q=size(Y,2);
R = pdist2(Y', Y', 'cosine');
ind=find(isnan(R));R(ind)=0;
oldRng=rng;
cleanup=onCleanup(@() rng(oldRng));
rng(para.seed,'twister');
W=rand(d,q);
Z=Y;
A=eye(q);
XtX=X'*X;
H=2*para.tau^2*(Y'*Y);
qpOptions=optimoptions('quadprog','Display','off', ...
    'Algorithm','interior-point-convex','OptimalityTolerance',1e-10, ...
    'ConstraintTolerance',1e-10,'MaxIterations',300);
obj=zeros(para.maxIter,1);

objold=BMLE_objective(X,Y,W,Z,A,R,para);
converged=false;
for it=1:para.maxIter
    Q=0.5./sqrt(sum(W.^2,2)+para.smoothEps);
    U=XtX+para.gamma*diag(Q);
    V=para.alpha*(Z'*Z);
    K=(1+para.alpha)*(X'*Z);
    W=lyap(U,V,-K);
    M=2*eye(q)+para.alpha*(W'*W)+para.beta*R;
    C=(1+para.alpha)*(X*W)+para.tau*Y*A+(1-para.tau)*Y;
    Z=C/M;
    if para.tau>0
        F=-2*para.tau*Y'*(Z-(1-para.tau)*Y);
        for j=1:q
            [aj,~,exitflag]=quadprog(H,F(:,j),[],[],ones(1,q),1, ...
                zeros(q,1),ones(q,1),[],qpOptions);
            if exitflag<=0, error('BMLE:QPFailure','A column %d QP failed (%d).',j,exitflag); end
            A(:,j)=aj;
        end
    end
    obj(it)=BMLE_objective(X,Y,W,Z,A,R,para);
    relativeChange=abs(obj(it)-objold)/max(abs(objold),eps);
    objold=obj(it);
    if para.verbose
        fprintf('BMLE %3d: objective=%.10g, relative change=%.3g\n',it,obj(it),relativeChange);
    end
    if relativeChange<para.tol
        converged=true;
        break;
    end
end
obj=obj(1:it);
if ~converged && para.verbose
    fprintf('Reached maxIter=%d before relative change < %.3g.\n',para.maxIter,para.tol);
end
end
