rng(8);
warning('off', 'all');
close all; 
format long;
load('Aderdeen.mat');

 a=[];
 c=[];
 d=[];
 b=[];
 e=[];
 WIOIRVFLc=[];

for i=1:1
%% Parameter Setting
rng(i)
L_max =200;                    % maximum hidden node number
tol = 0.00;                    % training tolerance
T_max =100;                    % maximun candidate nodes number
Lambdas = 1;% scope sequence
r =  1; % 1-r contraction sequence

nB = 1;       % batch size
% Model Initialization
M =WIOC_RVFL(L_max,T_max,tol,Lambdas,r ,nB);
%% Model Training
% M is the trained model
% per contains the training error and accuracy with respect to the increasing L
[M, per] = M.Classification(X, T,X2,T2);
disp(M);
% b=cat(2,b,M.L);
WIOIRVFLc=cat(1,WIOIRVFLc,per.Rate_test);
% c=cat(2,c,M.GetAccuracy(X, T));
% e=cat(2,e,M.GetAccuracy(X2, T2));
end

% b=mean(b)
% c_1=std(c)
% e_2=std(e)
% c=mean(c,2)
% e=mean(e,2)
% WIOIRVFLc=mean(WIOIRVFLc,1)
% save('WIOIRVFLader','WIOIRVFLc')
















