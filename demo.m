clc; clear;
addpath(genpath('.\'))
data=load('demo.mat');
X_train=double(data.train_data);
X_test=double(data.test_data);
Y_train=double(data.train_target);
Y_test=double(data.test_target);
Y_train = Y_train';
Y_test = Y_test';
Y_train(Y_train==0)=-1;
Y_test(Y_test==0)=-1;
assert(size(X_train,1)==size(Y_train,1) && size(X_test,1)==size(Y_test,1));
para=struct('alpha',100,'beta',0.001,'gamma',100,'tau',0.5, ...
    'maxIter',50,'tol',1e-3,'smoothEps',1e-12,'seed',1,'verbose',true);
t0=tic;
[W,obj]=BMLE(X_train,Y_train,para);
time=toc(t0);
[dumb idx] = sort(sum(W.*W,2),'descend');
feature_idx = idx(1:50);
Num = 10;Smooth = 1;
for i = 1:50
    fprintf('Running the program with the selected features - %d/50 \n',i);
    f=feature_idx(1:i);
    [Prior,PriorN,Cond,CondN]=MLKNN_train(X_train(:,f),Y_train',Num,Smooth);
    [HammingLoss,RankingLoss,Coverage,Average_Precision,macrof1,microf1,Outputs,Pre_Labels]=...
        MLKNN_test(X_train(:,f),Y_train',X_test(:,f),Y_test',Num,Prior,PriorN,Cond,CondN);
    HL_BMLE(i)=HammingLoss;
    RL_BMLE(i)=RankingLoss;
    CV_BMLE(i)=Coverage;
    AP_BMLE(i)=Average_Precision;
    MA_BMLE(i)=macrof1;
    MI_BMLE(i)=microf1;
end
save('demo_BMLE.mat','HL_BMLE','RL_BMLE','CV_BMLE'...
    ,'AP_BMLE','MA_BMLE' ,'MI_BMLE','feature_idx','time','obj');

