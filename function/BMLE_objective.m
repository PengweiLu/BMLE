function [value] = BMLE_objective(X,Y,W,Z,A,R,p)
if ~isfield(p,'smoothEps'), p.smoothEps=1e-12; end
row2=sum(W.^2,2);
terms=[norm(X*W-Z,'fro')^2, p.alpha*norm(Z*W'-X,'fro')^2, ...
    norm(Z-p.tau*Y*A-(1-p.tau)*Y,'fro')^2, ...
    p.beta*trace(R*Z'*Z), p.gamma*sum(sqrt(row2+p.smoothEps))];
value=sum(terms);
end
