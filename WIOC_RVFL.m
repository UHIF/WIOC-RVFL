%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Weighted Integrated Optimized Constructive Random-Vector Functional Links (Matlab)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Copyright (C) 2025
classdef WIOC_RVFL
    properties
        Name = 'Weighted Integrated Optimized Constructive Random-Vector Functional Link';
        version = '1.0 beta';
        % Basic parameters (networks structure)
        L       % hidden node number / start with 1
        W       % input weight matrix
        b       % hidden layer bias vector
        Beta    % output weight vector
        % Configurational parameters
        r       % regularization parameter
        tol     % tolerance
        Lambdas % random weights range, linear grid search
        L_max   % maximum number of hidden neurons
        T_max   % Maximum times of random configurations
        t
        Hkv     % Pseudoinverse matrix from the previous iteration
        Hk
        N
        m
        Output
        nB = 1 % how many node need to be added in the network in one loop
        verbose = 1 % display frequency
        COST = 0   % final error
        r_verbose
        %%%%%%%%%%%%%%%cost-sensitive learning
        rl % regular term
        r_k % cost-sensitive step size
        r_ok
        r_time % iteration number of cost-sensitive learning for each added node
        Flag_DL %if Flag_DL=1 RVFL else RVFLwoDL
        Q
        p
    end
    %% Funcitons and algorithm
    methods
        %% Initialize one SCN model
        function obj = WIOC_RVFL(L_max, T_max, tol, Lambdas, r , nB)
            format long; 
            obj.t=[];
            obj.rl=1000;
            obj.Flag_DL=0; %%RVFL OR RVFLwoDL
            obj.r_k=1.0001;
            obj.r_time=10;
            obj.r_verbose=1;
            obj.L =1;
            obj.p=2;
            if ~exist('L_max', 'var') || isempty(L_max)
                obj.L_max = 100;
            else
                obj.L_max = L_max;
                if L_max > 5000
                    obj.verbose = 5; % does not need too many output
                end
            end
            if ~exist('T_max', 'var') || isempty(T_max)
                obj.T_max=  100;
            else
                obj.T_max = T_max;
            end
            if ~exist('tol', 'var') || isempty(tol)
                obj.tol=  1e-4;
            else
                obj.tol = tol;
            end
            if ~exist('Lambdas', 'var') || isempty(Lambdas)
                obj.Lambdas=  1;
            else
                obj.Lambdas = Lambdas;
            end
            if ~exist('r', 'var') || isempty(r)
                obj.r =  1;
            else
                obj.r = r;
            end
            if ~exist('nB', 'var') || isempty(nB)
                obj.nB = 1;
            else
                obj.nB = nB;
            end
        end
                
        %% inequality equation return the ksi %%
        function  [obj, ksi] = InequalityEq(obj, eq, gk, r_L)
            ksi = ((eq'*gk)^2)/(gk'*gk) - (1 - r_L)*(eq'*eq);
        end
        %% Search for {WB,bB} of nB nodes
        function [WB, bB, Flag] = SC_Search(obj, X, E0)
            Flag =  0;% 0: continue; 1: stop; return a good node /or stop training by set Flag = 1
            WB  = [];
            bB  = [];
            [~,d] = size(X); % Get Sample and feature number
            [~,m] = size(E0);
            % Linear search for better nodes
            C = []; % container of kesi
            V=(eye(obj.N)-obj.Hk*obj.Hkv);
            for i_Lambdas = 1: length(obj.Lambdas)  % i index lambda
                Lambda = obj.Lambdas(i_Lambdas);    % Get the random weight and bias range
                % Generate candidates T_max vectors of w and b for selection
                WT = Lambda*( 2*rand(d, [obj.T_max])-1 ); % WW is d-by-T_max Lambda
                bT = Lambda*( 2*rand(1, [obj.T_max])-1 ); % bb is 1-by-T_max
                HT = logsig(bsxfun(@plus, X*WT, bT));
                HT=obj.Q*HT;
                for i_r = 1:length(obj.r)
                    r_L = obj.r(i_r); % get the regularization value
                    gk_t=V*HT;
                    % calculate the Ksi value
                    for t = 1: obj.T_max % searching one by one
                        % Calculate H_t
                        H_t = gk_t(:,t);%
                        % Calculate kesi_1 ... kesi_m
                        ksi_m = zeros(1, m);
                        for i_m = 1:m                            
                            eq = E0(:,i_m);
                            gk = H_t;
                            [obj, ksi_m(i_m)] = obj.InequalityEq(eq, gk, r_L);
                        end
                        Ksi_t = sum(ksi_m);                         
                        if min(ksi_m) > 0
                            C = cat(2,C, Ksi_t);
                            WB  = cat(2, WB, WT(:,t));
                            bB  = cat(2, bB, bT(:,t));
                        end
                    end
                    nC = length(C);
                    if nC >= obj.nB
                        break; % r loop
                    else
                        continue;
                    end
                end %(r)
                if nC >= obj.nB
                    break; % lambda loop
                else
                    continue;
                end
            end % (lambda)
            % Return the good node / or stop the training.
            if nC>= obj.nB%
                [~, I] = sort(C, 'descend');
                I_nb = I(1:obj.nB);
                WB = WB(:, I_nb);
                bB = bB(:, I_nb);
                %HB = HB(:, I_nb);
            end
            if nC == 0 || nC<obj.nB % discard w b
                disp('End Searching ...');
                Flag = 1;
            end
        end
        
        %% Add nodes to the model
        function obj = AddNodes(obj, w_L, b_L)
            obj.W = cat(2,obj.W, w_L);
            obj.b = cat(2,obj.b, b_L);
            obj.L = length(obj.b);
        end
   

        %% computepinv
        function [obj, O, E, Error,Error_test ] = UpgradeRVFL(obj, X, T,X2,T2)
            H = obj.GetH(X);%
            H=obj.Q*H;
            T=obj.Q*T;
            H_test=obj.GetH(X2);
            obj.Hk=H;
            obj = obj.ComputeBeta(H,T);
            O_test=H_test*obj.Beta;
            O = H*obj.Beta;
            E = T - O;
            E_test=T2 - O_test;
            Error =  Tools.RMSE(E);
            Error_test= Tools.RMSE(E_test);
            obj.COST = Error;
        end     
        
        %% ComputeBeta
        function [obj, Beta] = ComputeBeta(obj, H, T)
            if obj.Flag_DL == 1
                obj.Hkv= (H'*H+eye(obj.L+obj.m)*obj.rl)\H';
            else
                obj.Hkv= (H'*H+eye(obj.L)*obj.rl)\H';
            end
            Beta = obj.Hkv*T;
            obj.Beta = Beta;
        end             
        %% Regression
        function [obj, per] = Regression(obj, X, T,X2,T2)             
            per.Error = [];
            per.Error_test=[];
            E = T;
            obj.t=[];
            [obj.N,~] = size(X);
            obj.Hk=zeros(obj.N,obj.N);
            obj.Hkv=zeros(obj.N,obj.N);
            Error =  Tools.RMSE(E);
            disp(obj.Name);
            tic
            while (obj.L < obj.L_max) && (Error > obj.tol)            
                if mod(obj.L, obj.verbose) == 0
                    fprintf('L:%d\t\tRMSE:%.6f \r', obj.L, Error );
                end
                [w_L, b_L, Flag] = SC_Search(obj, X, E);% Search for candidate node / Hidden Parameters
                if Flag == 1
                    break;% could not find enough node
                end
                obj = AddNodes(obj, w_L, b_L);                 
                [obj, ~ , E, Error,Error_test ] = obj.UpgradeRVFL(X, T,X2,T2); % Calculate Beta/ Update all 
                per.Error_test = cat(2, per.Error_test, repmat(Error_test, 1, obj.nB));         
                %log
                per.Error = cat(2, per.Error, repmat(Error, 1, obj.nB));

            end% while
            
            obj.t=  toc;
            fprintf('#L:%d\t\tRMSE:%.6f \r', obj.L, Error );
            disp(repmat('*', 1,30));
        end
        
        %% Classification
        function [obj, per] = Classification(obj, X, T,X2,T2)            
            per.Error = []; % Cost function error
            per.Rate = [];  % Accuracy Rate
            per.Rate_test=[];
            E = T;
            Error =  Tools.RMSE(E);            
            Rate = 0;
            [obj.N,obj.m] = size(X);
            obj.Hk=zeros(obj.N,obj.N);
            obj.Hkv=zeros(obj.N,obj.N);
            disp(obj.Name);
            Rate=0;
             tic
            obj.Q=zeros(obj.N);
            for i=1:obj.N
                 obj.Q(i,i)=1;
            end

            while (obj.L < obj.L_max) && (Error > obj.tol)%&&(Rate<0.8)
                if mod(obj.L, obj.verbose) == 0
                    fprintf('L:%d\t\t RMSE:%.6f; \t\tRate:%.2f\r', obj.L, Error, Rate);
                end
                [w_L, b_L, Flag] = SC_Search(obj, X, E);
                if Flag == 1
                    break;% could not find enough node
                end
                obj = AddNodes(obj, w_L, b_L);                
                [obj, ~, E, Error,Error_test ] = obj.UpgradeRVFL(X, T,X2,T2); % Calculate Beta/ Update all
                O = obj.GetLabel(X);
                Rate = 1- confusion(T',O');
                %  Update output weights
                if mod(obj.L, obj.r_verbose) == 0
                     for ii=1:obj.r_time
                           A=sum(abs(O-T),2);
                           A=find(A);
                           m=size(A);
                           for j=1:m
                               obj.Q(A(j),A(j))=obj.Q(A(j),A(j))*obj.r_k;
                           end
                           obj.Q=obj.N*obj.Q/sum(diag(obj.Q));
                          [obj, ~, E, Error,Error_test ] = obj.UpgradeRVFL(X, T,X2,T2); 
                           O = obj.GetLabel(X);
                           Rate = 1- confusion(T',O');
           
                     end
                end
                O2= obj.GetLabel(X2);
                Rate = 1- confusion(T',O');
                Rate_test=1-confusion(T2',O2')
                % Training LOG
                per.Error = cat(2, per.Error, repmat(Error, 1, obj.nB));
                per.Rate = cat(2, per.Rate,  repmat(Rate, 1, obj.nB));
                per.Rate_test=cat(2, per.Rate_test,  repmat(Rate_test, 1, obj.nB));
                
                
            end% while
            fprintf('#L:%d\t\t RMSE:%.6f; \t\tRate:%.2f\r', obj.L, Error, Rate);
            disp(repmat('*', 1,30));
            obj.t=toc;
        end

        %% Output Matrix of hidden layer
        function H = GetH(obj, X)
            H =  obj.ActivationFun(X);
            if obj.Flag_DL == 1
                H = [X H];
            end
        end
        % Sigmoid function
        function H = ActivationFun(obj, X)
            H = logsig(bsxfun(@plus, X*[obj.W],[obj.b]));              
        end
        %% Get Output
        function O = GetOutput(obj, X)
            H = obj.GetH(X);
            O = H*[obj.Beta];
        end
        %% Get Label
        function O = GetLabel(obj, X)
            O = GetOutput(obj, X);
            O = Tools.OneHotMatrix(O);
        end
        %% Get Accuracy
        function [Rate, O] = GetAccuracy(obj, X, T)
            O = obj.GetLabel(X);
            Rate = 1- confusion(T',O');
        end
        %% Get Error, Output and Hidden Matrix
        function [Error, O, H, E] = GetResult(obj, X, T)
            % X, T are test data or validation data
            H = obj.GetH(X);
            O = H*(obj.Beta);
            E = T - O;
            Error =  Tools.RMSE(E);
        end
         
        function obj=Experi(obj,w_e,b_e,r_e,Ee,X)
            g_L = logsig(bsxfun(@plus, X*w_e,b_e));
            E1=(g_L-Ee)'*(g_L-Ee);
            E2=g_L'*g_L;
            E3=Ee'*Ee;
            E4=Ee'*g_L;
            E5=(E4^2)/(E3*E2);
            E6=1-r_e;
            obj.e1=cat(2,obj.e1,E1);
            obj.e2=cat(2,obj.e2,E2);
            obj.e3=cat(2,obj.e3,E3);
            obj.e4=cat(2,obj.e4,E4);
            obj.e5=cat(2,obj.e5,E5);
            obj.e6=cat(2,obj.e6,E6);      
        end
            
    end % methods
end % class
