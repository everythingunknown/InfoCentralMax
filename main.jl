using Graphs
using SparseArrays
using PyCall
using LinearAlgebra
using Distributions
using Printf
using DataStructures
using Random
using Laplacians
using Base.Threads
using ProgressMeter

function is_symmetric(A::AbstractMatrix)
    return A == A'
end

mutable struct MyGraph
    n::Int
    m::Int
    D_vec::Vector{Int}
    A::SparseMatrixCSC{Int, Int}
    edge::Set{Tuple{Int, Int}}
end
@inline function rademacher_vec!(q::Vector{Float64}, inv_sqrt_t::Float64, rng::AbstractRNG)
    @inbounds for i in eachindex(q)
        q[i] = (rand(rng, Bool) ? inv_sqrt_t : -inv_sqrt_t)
    end
    return q
end
function read_graph_relabel(filename::String; delimiter::Union{Nothing,Char}=nothing)
    t1 = time()

    # Map raw node id/name -> 1..N
    node2idx = Dict{Any, Int}()
    idx2node = Any[]  # optional reverse mapping

    # Store unique undirected edges in mapped indices
    seen = Set{Tuple{Int, Int}}()

    origin_n = 0
    origin_m = 0

    # Track self-loops (after mapping)
    self_loops = Set{Int}()

    # Helper: get or assign a new index for a raw node label
    function get_idx!(x)
        if haskey(node2idx, x)
            return node2idx[x]
        else
            origin_n += 1
            node2idx[x] = origin_n
            push!(idx2node, x)
            return origin_n
        end
    end

    # First pass: read edges, build mapping, collect edges (mapped)
    open(filename, "r") do f
        for line in eachline(f)
            s = strip(line)
            if isempty(s) || startswith(s, "%") || startswith(s, "#")
                continue
            end

            tokens = delimiter === nothing ? split(s) : split(s, delimiter)
            if length(tokens) < 2
                continue
            end

            # Parse as Int if possible, otherwise keep as String
            u_raw = tryparse(Int, tokens[1])
            v_raw = tryparse(Int, tokens[2])
            u = u_raw === nothing ? tokens[1] : u_raw
            v = v_raw === nothing ? tokens[2] : v_raw

            iu = get_idx!(u)
            iv = get_idx!(v)

            # Detect self-loop
            if iu == iv
                push!(self_loops, iu)
                continue
            end

            e = iu < iv ? (iu, iv) : (iv, iu)
            if !(e in seen)
                push!(seen, e)
                origin_m += 1
            end
        end
    end

    # Print self-loop info (based on mapped indices)
    if !isempty(self_loops)
        println("Self-loops detected: ", length(self_loops), " (mapped node indices).")
        println("Example self-loop nodes (mapped): ", collect(Iterators.take(self_loops, min(10, length(self_loops)))))
    else
        println("No self-loops detected.")
    end

    # Build graph on mapped vertex set 1..origin_n
    g = SimpleGraph(origin_n)
    for (u, v) in seen
        add_edge!(g, u, v)
    end

    # Report maximum-degree node in the full (relabelled) graph
    if origin_n > 0
        maxdeg = -1
        maxnode = 1
        for i in 1:origin_n
            d = degree(g, i)
            if d > maxdeg
                maxdeg = d
                maxnode = i
            end
        end
        println("Max-degree node in relabelled graph: node = ", maxnode, ", degree = ", maxdeg)
    end

    # ------------------------------------------------------------
    # 1) Extract the largest connected component (LCC)
    # ------------------------------------------------------------
    comps = connected_components(g)
    if isempty(comps)
        error("No connected components found. The graph might be empty.")
    end
    lcc = comps[argmax(length.(comps))]
    lcc_set = Set(lcc)

    # ------------------------------------------------------------
    # 2) Build a MyGraph object from the LCC (reindex to 1..n_lcc)
    # ------------------------------------------------------------
    n_lcc = length(lcc)
    old2new = Dict{Int, Int}(v => i for (i, v) in enumerate(lcc))

    lcc_edges = Set{Tuple{Int, Int}}()
    m_lcc = 0
    for u_old in lcc
        for v_old in neighbors(g, u_old)
            if v_old in lcc_set
                u_new = old2new[u_old]
                v_new = old2new[v_old]
                e = u_new < v_new ? (u_new, v_new) : (v_new, u_new)
                if !(e in lcc_edges)
                    push!(lcc_edges, e)
                    m_lcc += 1
                end
            end
        end
    end

    # Degree vector for the LCC
    D_vec = zeros(Int, n_lcc)
    for (u, v) in lcc_edges
        D_vec[u] += 1
        D_vec[v] += 1
    end

    # Sparse adjacency matrix for the LCC
    I = Int[]
    J = Int[]
    V = Int[]
    for (u, v) in lcc_edges
        push!(I, u); push!(J, v); push!(V, 1)
        push!(I, v); push!(J, u); push!(V, 1)
    end
    A = sparse(I, J, V, n_lcc, n_lcc)

    graph = MyGraph(n_lcc, m_lcc, D_vec, A, lcc_edges)

    # ------------------------------------------------------------
    # 3) Check whether A is symmetric and print the result
    # ------------------------------------------------------------
    println("Adjacency matrix A is symmetric: ", is_symmetric(graph.A))

    # ------------------------------------------------------------
    # 4) Print original (n, m) and LCC (n, m)
    # ------------------------------------------------------------
    println("Original (relabelled) graph: n = ", origin_n, ", m = ", origin_m)
    println("Largest connected component: n = ", graph.n, ", m = ", graph.m)

    # Report maximum-degree node in the LCC (mapped within the LCC)
    if graph.n > 0
        maxdeg_lcc = -1
        maxnode_lcc = 1
        for i in 1:graph.n
            d = graph.D_vec[i]
            if d > maxdeg_lcc
                maxdeg_lcc = d
                maxnode_lcc = i
            end
        end
        println("Max-degree node in LCC (LCC-mapped): node = ", maxnode_lcc, ", degree = ", maxdeg_lcc)
    end

    t2 = time()
    println("Reading graph (with relabel) done ...... in $(t2 - t1) seconds.")

    # Return mapping as well for downstream usage if needed
    return graph
end

function cc(dataset,p,epsilon,alpha_0)

    matA=dataset';
    p=p';#100x1
    alpha_01=zeros(length(alpha_0),1);
    for i in 1:length(alpha_0)
        alpha_01[i,1]=alpha_0[i];
    end
    alpha_0=alpha_01;#(k,1)
    SmatA=size(matA);
    m=SmatA[1];#100
    n=SmatA[2];#k
    pp=zeros(m,n);
    for i in 1:n
        pp[:,i]=p;#100x1--100Xk
    end
    diffmat=matA-pp;
    diffmat2=diffmat'*diffmat;
    diffmn=size(diffmat2)
    diffm=diffmn[1];
    eudis = Vector(undef, diffm);
    for i in 1:diffm
        eudis[i]=sqrt(diffmat2[i,i]);
    end
    min_index=argmin(eudis);
    p_pp=matA[:,min_index];
    p_p=zeros(m,1);
    for i in 1:m
        p_p[i,1]=p_pp[i];
    end
    alpha=zeros(1,n);
    alpha[1,min_index]=1;
    if size(alpha_0)[1]==n && n>1
        rcal=size(alpha_0);
        ral=rcal[1];
        cal=rcal[2];
        if ral>cal
            alpha_0=alpha_0';
        end
        for i in 1:n
            alpha[1,i]=alpha_0[1,i]
        end
        p_p=matA*alpha';
    end
    distance=eudis[min_index];
    if n<=1
        distance=eudis[min_index];
        inorout=0;
        p_prime1=p_p;
        alpha_coe1=alpha;
        dist1=distance;
        return inorout,p_prime1,alpha_coe1,dist1;
    end
    inorout=1;
    dist_vp=sum(diffmat2,dims=1);
    beta_list=zeros(n,1);


    #println(sqrt((p-p_p)'*(p-p_p))[1,1]);
    while sqrt((p-p_p)'*(p-p_p))[1,1]>10
        found=0;
        att=(p-p_p)'*(p-p_p);
        distance = sqrt(att);
        mnp_p=size(p_p);
        p_p2=zeros(mnp_p[1],n);
        for i in 1:n
            p_p2[:,i]=p_p;
        end
        ppv=p_p2-matA;
        norm2_ppv=sum(ppv.^2,dims=1);
        norm2_ppvab=size(norm2_ppv);
        norm_ppv=zeros(norm2_ppvab[1],norm2_ppvab[2]);
        for i in 1:norm2_ppvab[2]
            norm_ppv[1,i]=sqrt(norm2_ppv[1,i]);
        end
        gd=matA'*(p-p_p);#kx100*100x1=kx1
        p_norm=p'*p;
        p_p_norm=p_p'*p_p;
        dist_diff=ones(size(gd)[1],1);
        for i in 1:size(gd)[1]
            dist_diff[i,1]=(p_norm-p_p_norm)[1]-gd[i,1]*2;
        end
        index_pivot=[];
        for i in 1:size(dist_diff)[1]
            if dist_diff[i,1]<=0
                push!(index_pivot,i);
            end
        end
        gd2=zeros(size(gd)[1],1);
        for i in 1:size(gd)[1]
            gd2[i,:]=p_p'*(p_p-p)+gd[i,:];
        end
        pre_beta_list=gd2./norm2_ppv';
        for i in 1:size(pre_beta_list)[1]
            if pre_beta_list[i,1]==Inf
                pre_beta_list[i,1]=0;
            end
            if pre_beta_list[i,1]==-Inf
                pre_beta_list[i,1]=0;
            end
        end
        if length(index_pivot)==0
            found=0;
        else
            geq_index=[];
            leq_index=[];
            for i in 1:size(pre_beta_list)[1]
                if pre_beta_list[i,1]>0
                    push!(geq_index,i);
                end
            end
            for i in 1:size(pre_beta_list)[1]
                if pre_beta_list[i,1]<0
                    push!(leq_index,i);
                end
            end
            pre_beta_listnew=[];
            for i in geq_index
                push!(pre_beta_listnew,pre_beta_list[i,1])
            end
            push!(pre_beta_listnew,1);
            a_newmin=sort(pre_beta_listnew);
            mina=[];
            for i in 1:length(a_newmin)
                push!(mina,i)
            end
            if length(mina)!=0
                beta_list[geq_index].=a_newmin[mina[1]];
            end
            if length(leq_index)!=0
                alpha2=(alpha[leq_index])./(alpha[leq_index].-ones(length(leq_index)));#(1xk)
                alpha3=pre_beta_list[leq_index];#(kx1)
                for i in 1:length(leq_index)
                    push!(alpha3,alpha2[i]);
                end
                alpha3=sort(alpha3);
                maxalpha3=alpha3[length(alpha3)];
                beta_list[leq_index].=maxalpha3;
            end
            beta_list2=zeros(size(beta_list)[1],size(beta_list)[2]);
            for i in 1:size(beta_list)[1]
                beta_list2[i,1]=abs(beta_list[i,1]);
            end
            this_len=beta_list2.*norm_ppv';
            v_index=argmax(this_len);
            beta=beta_list[v_index[1]];
            alpha=(1-beta)*alpha;
            alpha[v_index[1]]=alpha[v_index[1]]+beta;
            p_p=(1-beta)*p_p+beta*matA[:,v_index[1]];
            found=1;
            if beta<=1e-8
                bata=0;
                found=0;
            end
        end
        if found==0
            inorout=0;
            break;
        end
    end
    p_prime=p_p;
    alpha_coe=alpha;
    dist=distance;
    return inorout,p_prime,alpha_coe,dist;
end

function bb(mat_A,K)
    # t1=time();
    MN=size(mat_A);
    NN=MN[1];#600
    MM=MN[2];#100
    epsilon=0.8;
    eudis=sum(mat_A.*mat_A,dims=2);#(600,1)
    max_index=argmax(eudis)[1];#529
    index_set=zeros(Int,1,NN);#(1,600)
    index_set[max_index]=1;
    #print("最远距离");
    #println(eudis[max_index]);
    candidate_set=ones(Int,1,NN);#(1,600)
    candidate_set[max_index]=0;
    index_series2=union(1:NN);#(1,600)
    setdiff!(index_series2,max_index);
    alpha_zero=ones(sum(index_set),1);#(1,600)
    pre_index2=[];
    index_set2=[];
    candidate_set2=[];
    push!(index_set2,max_index);
    push!(candidate_set2,max_index);
    push!(pre_index2,max_index);
    # mustindex=[];
    # for i=1:MM
    #     amax=argmax(mat_A[:,i]);
    #     amin=argmin(mat_A[:,i]);
    #     push!(mustindex,amax);
    #     push!(mustindex,amin);
    # end
    # mustindex=union(mustindex)
    # println(mustindex);
    tmp_set=Int[];
    all_set=union(1:NN)
    selc=zeros(Int,NN);
    selc[max_index]=1;
    tmp_set=union(1:NN);
    setdiff!(tmp_set,max_index)
    tmp_add=Int[];
    tot=0;
    t2=time();
    # tt1=t2-t1;
    # print("tt1");
    # println(tt1);
    # while sum(index_set)<K
    #     candidate_set=ones(Int,1,NN);
    #    for i in 1:size(index_set)[2]
    #        if index_set[1,i]==1
    #            candidate_set[1,i]=0;
    #            push!(candidate_set2,i);
    #        end
    #    end
        while sum(candidate_set)>0
            # println(sum(candidate_set));
            # println(length(index_set2));

            t3=time();
            saz=size(alpha_zero);
            azN=saz[1];
            azM=saz[2];

            if length(index_set2)!=azN && length(pre_index2)!=0
                pre_series=pre_index2;
                now_index_set=index_set2;
                tmp_idx=sortperm(now_index_set);
                lennow=length(now_index_set);
                alpha_zero2=zeros(lennow,azM)
                for i in 1:lennow
                    if tmp_idx[i]!=lennow
                        alpha_zero2[i,:]=alpha_zero[tmp_idx[i],:];
                    else
                        alpha_zero2[i,:]=alpha_zero2[i,:];
                    end
                end
                alpha_zero=alpha_zero2;
                pre_index2=ones(Int,1,length(index_set2));
                for i = 1:length(index_set2)
                    pre_index2[i]=index_set2[i];
                end
            end
            # len=length(index_series2);

            # rnd_ind=rand(1:len,1,1);
            # this_index=index_series2[rnd_ind[1]];
            if tot%1000==0
                tmp_set=setdiff(tmp_set,tmp_add)
                tmp_add=Int[];
                #println(tot)
            end
            this_index=rand(tmp_set)
            while selc[this_index]==1
                this_index=rand(tmp_set)
            end


            this_data=mat_A[index_set2,:];
            p=mat_A[this_index,:];#新点的向量(100,)
            mn=size(mat_A);
            pp=zeros(1,mn[2]);#（1，100）
            for i in 1:mn[2]
                pp[1,i]=p[i];
            end
            alpha_zeronew=alpha_zero[:,1];
            
            inorout,p_prime,alpha_coe,dist=cc(this_data,pp,epsilon,alpha_zeronew);
            
            if inorout==1
                ta1=time();
                candidate_set[1,this_index]=0;
                push!(candidate_set2,this_index);
                push!(tmp_add,this_index);
                tot+=1;
                selc[this_index]=1;
                # setdiff!(index_series2,this_index);
                ta2=time();
                tta1=ta2-ta1;
                # print("tta1");
                # println(tta1);
            else
                direction=p_prime.-pp;
                index_series2=setdiff(index_series2,candidate_set2)
                S_data=mat_A[index_series2,:];
                # println(size(S_data));
                projected_val=S_data*direction;
                index_2=argmin(projected_val);
                index_candidate_2=index_series2[index_2[1]];
                if index_set[index_candidate_2]==0
                    index_set[index_candidate_2]=1;
                    push!(index_set2,index_candidate_2);
                    if length(index_set2)>=K
                       break;
                   end
                    candidate_set[index_candidate_2]=0;
                    push!(candidate_set2,index_candidate_2);
                    push!(tmp_add,index_candidate_2);
                    selc[index_candidate_2]=1;
                    tot+=1;
                    # setdiff!(index_series2,index_candidate_2);
                end
            end
            # t6=time();
            # tt4=t6-t5;
            # print("tt4");
            # println(tt4);
        end
    # end
    return index_set2;
end

function approxconv_fixedK_bb(P::AbstractMatrix{Float64}, K::Int;
                             ensure_v::Bool=true)

    n, t = size(P)
    Kuse = min(K, n)

    # bb 返回的是 P 的行号索引
    idx = bb(P, Kuse)

    X = Set{Int}()
    for i in idx
        if 1 <= i <= n
            push!(X, i)
        end
    end

    if ensure_v
        push!(X, n)   # n 代表 v 的 embedding 点
    end

    # 极端情况下补齐（工程防御）
    while length(X) < Kuse
        push!(X, rand(1:n))
    end

    return collect(X)
end


# ------------------------------------------------------------
# 1) Return the max-degree node (mapped index) and its degree
# ------------------------------------------------------------
function max_degree_node(g::MyGraph)
    # g.D_vec stores degrees for nodes 1..g.n
    dmax = -1
    imax = 1
    @inbounds for i in 1:g.n
        di = g.D_vec[i]
        if di > dmax
            dmax = di
            imax = i
        end
    end
    return imax, dmax
end

# ------------------------------------------------------------
# Helpers for information centrality
# ------------------------------------------------------------

# Build grounded Laplacian L_v by removing row/col v from L = D - A
function grounded_laplacian(g::MyGraph, v::Int)
    n = g.n
    @assert 1 <= v <= n "v must be in 1..n"

    # Sparse Laplacian: L = Diagonal(D_vec) - A
    L = spdiagm(0 => g.D_vec) - g.A

    # Indices excluding v
    idx = Vector{Int}(undef, n - 1)
    p = 1
    @inbounds for i in 1:n
        if i != v
            idx[p] = i
            p += 1
        end
    end

    # Grounded Laplacian (still sparse)
    Lv = L[idx, idx]
    return Lv
end

# Hutchinson estimator for trace(inv(Lv))
# trace(inv(Lv)) ≈ (1/s) * Σ z' * (Lv \ z), where z is Rademacher (+1/-1)
function approx_trace_inv_hutchinson(Lv::SparseMatrixCSC{T,Int};
                                    nsamples::Int=60,
                                    rng::AbstractRNG=Random.default_rng()) where {T<:Real}
    n = size(Lv, 1)

    # Sparse Cholesky once; solves will be fast
    # Lv should be SPD for connected graphs after grounding
    F = cholesky(Symmetric(Lv); check=true)

    acc = 0.0
    z = Vector{Float64}(undef, n)
    @inbounds for _ in 1:nsamples
        # Rademacher vector
        for i in 1:n
            z[i] = rand(rng, Bool) ? 1.0 : -1.0
        end
        x = F \ z
        acc += dot(z, x)
    end
    return acc / nsamples
end

# ------------------------------------------------------------
# 2) Information centrality of a target node v
#    - Exact inverse for n < 10000
#    - Approximate trace(inv(Lv)) for n >= 10000
#
# Definition used:
#   C_info(v) = ( (1/(n)) * trace(Lv^{-1}) )^{-1} = (n) / trace(Lv^{-1})
# ------------------------------------------------------------
function information_centrality(g::MyGraph, v::Int;
                                n_exact_threshold::Int=20_000,
                                nsamples::Int=60,
                                rng::AbstractRNG=Random.default_rng())
    n = g.n
    @assert 1 <= v <= n "v must be in 1..n"

    Lv = grounded_laplacian(g, v)

    # Always run the approximate algorithm
    trInv_hat = approx_trace_inv_hutchinson(Lv; nsamples=nsamples, rng=rng)
    C_hat = n / trInv_hat

    if n < n_exact_threshold
        # Additionally run the exact algorithm for small graphs
        Lv_dense = Matrix(Lv)
        InvLv = inv(Lv_dense)
        trInv = tr(InvLv)
        C = n / trInv

        abs_err = abs(C_hat - C)
        rel_err = abs_err / (abs(C) + eps(Float64))

        println("Information centrality (exact + approximate):")
        println("  target node v = ", v)
        println("  graph size n = ", n)
        println("  trace(inv(L_v)) exact = ", trInv)
        println("  trace(inv(L_v)) approx = ", trInv_hat)
        println("  C_info(v) exact = ", C)
        println("  C_info(v) approx = ", C_hat)
        println("  absolute error = ", abs_err)
        println("  relative error = ", rel_err)

        return C
    else
        println("Information centrality (approximate only):")
        println("  target node v = ", v)
        println("  graph size n = ", n)
        println("  Hutchinson samples = ", nsamples)
        println("  estimated trace(inv(L_v)) = ", trInv_hat)
        println("  C_info(v) ≈ ", C_hat)

        return C_hat
    end
end

# ------------------------------------------------------------
# Helpers: make a (deep-ish) copy of MyGraph without modifying original
# ------------------------------------------------------------
function copy_mygraph(g::MyGraph)
    return MyGraph(g.n, g.m, copy(g.D_vec), copy(g.A), Set(g.edge))
end

# ------------------------------------------------------------
# Helper: grounded index mapping
# Given original node id i in 1..n and grounded node v,
# map i -> idx in 1..(n-1) for the grounded Laplacian coordinates.
# Return 0 if i == v (grounded node has no coordinate).
# ------------------------------------------------------------
@inline function grounded_index(i::Int, v::Int)::Int
    if i == v
        return 0
    elseif i < v
        return i
    else
        return i - 1
    end
end

# ------------------------------------------------------------
# Helper: build b_e for an edge (i,j) under grounding at v.
# b_e lives in R^(n-1).
# - If neither endpoint is v: b = e_i - e_j in grounded coordinates.
# - If one endpoint is v: b = +/- e_other (sign does not matter for the formulas used).
# ------------------------------------------------------------
function be_vector(n::Int, v::Int, i::Int, j::Int)
    nv = n - 1
    b = zeros(Float64, nv)

    gi = grounded_index(i, v)
    gj = grounded_index(j, v)

    if gi != 0
        b[gi] += 1.0
    end
    if gj != 0
        b[gj] -= 1.0
    end
    return b
end

# ------------------------------------------------------------
# Helper: compute grounded Laplacian (dense) and its inverse (dense)
# NOTE: This is for the NaiveGreedy algorithm (explicit inverse updates).
# ------------------------------------------------------------
function grounded_laplacian_dense(g::MyGraph, v::Int)
    n = g.n
    @assert 1 <= v <= n "v must be in 1..n"

    L = spdiagm(0 => g.D_vec) - g.A

    idx = Vector{Int}(undef, n - 1)
    p = 1
    @inbounds for i in 1:n
        if i != v
            idx[p] = i
            p += 1
        end
    end

    Lv = Matrix(L[idx, idx])
    return Lv
end

# ------------------------------------------------------------
# Grounded index mapping:
# original node i in 1..n -> grounded coordinate in 1..(n-1)
# return 0 if i == v (grounded node)
# ------------------------------------------------------------
@inline function grounded_index(i::Int, v::Int)::Int
    if i == v
        return 0
    elseif i < v
        return i
    else
        return i - 1
    end
end

# ------------------------------------------------------------
# Point-index -> original node-index mapping for the embedding points:
# embedding indices are 1..(n-1) for non-grounded nodes, plus index n representing v.
# ------------------------------------------------------------
@inline function point_to_node(x::Int, n::Int, v::Int)::Int
    if x == n
        return v
    elseif x < v
        return x
    else
        return x + 1
    end
end

function approxconv_fixedK(P::AbstractMatrix{Float64}, K::Int;
                           rng::AbstractRNG=Random.default_rng(),
                           ndirs::Int=300)
    n, t = size(P)
    X = Set{Int}()

    # Always include the farthest-from-origin point as a seed (often useful)
    norms2 = vec(sum(P .* P, dims=2))
    push!(X, argmax(norms2))

    # Random directions: collect argmax/argmin of dot products
    for _ in 1:ndirs
        r = randn(rng, t)
        scores = P * r
        push!(X, argmax(scores))
        push!(X, argmin(scores))
        if length(X) >= K
            break
        end
    end

    # If still not enough, fill with random indices
    while length(X) < min(K, n)
        push!(X, rand(rng, 1:n))
    end

    return collect(X)
end

# ------------------------------------------------------------
# Find the best (valid) farthest pair among indices X in embedding.
# We scan all pairs in X (K<=100 => OK), sort by distance descending,
# and return the first pair that maps to a non-edge and not in S.
# ------------------------------------------------------------
function choose_farthest_valid_edge(P::AbstractMatrix{Float64},
                                   X::Vector{Int},
                                   g_edge::Set{Tuple{Int,Int}},
                                   S_edge::Set{Tuple{Int,Int}},
                                   n::Int, v::Int)

    K = length(X)
    pairs = Vector{Tuple{Float64,Int,Int}}()
    sizehint!(pairs, K*(K-1) ÷ 2)

    @inbounds for a in 1:K-1
        xa = X[a]
        pa = @view P[xa, :]
        for b in a+1:K
            xb = X[b]
            pb = @view P[xb, :]
            d2 = sum((pa .- pb) .^ 2)
            push!(pairs, (d2, xa, xb))
        end
    end

    sort!(pairs, by = x -> x[1], rev = true)

    for (d2, x, y) in pairs
        i = point_to_node(x, n, v)
        j = point_to_node(y, n, v)
        if i == j
            continue
        end
        e = i < j ? (i, j) : (j, i)

        # Must be a missing edge and not selected before
        if !(e in g_edge) && !(e in S_edge)
            return e, d2
        end
    end

    return nothing, -Inf
end
# ------------------------------------------------------------
# Update grounded Laplacian Lv <- Lv + b_e b_e'
# without explicitly forming b_e.
#
# Case 1: edge (i,j) with i!=v and j!=v:
#   add +1 to diag gi, gj and add -1 to offdiag (gi,gj),(gj,gi)
# Case 2: edge includes v:
#   b = e_u (sign irrelevant) => add +1 to diag g(u)
# ------------------------------------------------------------
function add_edge_to_grounded_laplacian!(Lv::SparseMatrixCSC{Float64,Int},
                                        n::Int, v::Int, i::Int, j::Int)
    @assert 1 <= i <= n && 1 <= j <= n && i != j

    if i == v || j == v
        u = (i == v) ? j : i
        gu = grounded_index(u, v)
        @assert gu != 0
        Lv[gu, gu] = Lv[gu, gu] + 1.0
        return
    end

    gi = grounded_index(i, v)
    gj = grounded_index(j, v)
    @assert gi != 0 && gj != 0

    Lv[gi, gi] = Lv[gi, gi] + 1.0
    Lv[gj, gj] = Lv[gj, gj] + 1.0
    Lv[gi, gj] = Lv[gi, gj] - 1.0
    Lv[gj, gi] = Lv[gj, gi] - 1.0
end

# ------------------------------------------------------------
# Helper: add an edge to the WORKING graph (updates A, D_vec, edge, m)
# Does NOT touch the original graph (we operate on a copied graph).
# ------------------------------------------------------------
function add_edge_mygraph!(g::MyGraph, i::Int, j::Int)
    @assert 1 <= i <= g.n && 1 <= j <= g.n && i != j

    e = i < j ? (i, j) : (j, i)
    if e in g.edge
        return false
    end

    # Update edge set and edge count
    push!(g.edge, e)
    g.m += 1

    # Update degrees
    g.D_vec[i] += 1
    g.D_vec[j] += 1

    # Update adjacency matrix (undirected)
    g.A[i, j] = 1
    g.A[j, i] = 1

    return true
end

function naive_greedy_info_centrality_log(g::MyGraph, v::Int;
                                         k::Int=10,
                                         n_exact_threshold::Int=20_000,
                                         nsamples::Int=60,
                                         rng::AbstractRNG=Random.default_rng())

    n = g.n
    @assert 1 <= v <= n "v must be in 1..n"
    @assert k >= 1 "k must be >= 1"

    # Work on a copy so the original graph is not modified
    g_work = copy_mygraph(g)

    t1 = time()

    # ---------- logging config ----------
    logfile = "info_centrality_logs.txt"
    alg_name = "NaiveGreedy_log"
    # ------------------------------------

    println("=== NaiveGreedy (log) start ===")
    C0 = information_centrality(g_work, v;
                               n_exact_threshold=n_exact_threshold,
                               nsamples=nsamples,
                               rng=rng)

    # ---- log k = 0 ----
    open(logfile, "a") do io
        println(io,
            alg_name, ", n=", n,
            ", elapsed=", time() - t1,
            ", added=0",
            ", C_info=", C0
        )
    end
    # -------------------

    # Build candidate set: all missing edges (i<j) not in current edge set
    C = Set{Tuple{Int,Int}}()
    for i in 1:n
        for j in (i+1):n
            e = (i, j)
            if !(e in g_work.edge)
                push!(C, e)
            end
        end
    end

    println("  number of candidate edges |C| = ", length(C))

    # If k exceeds available candidates, cap it
    k_eff = min(k, length(C))
    if k_eff < k
        println("Warning: requested k = $k but only $(length(C)) candidate edges available. Using k = $k_eff.")
    end

    # Compute grounded Laplacian inverse once (dense) and update via Sherman–Morrison
    Lv = grounded_laplacian_dense(g_work, v)
    Lv_inv = inv(Lv)  # dense inverse

    println("Matrix Inversion Done.")

    S = Vector{Tuple{Int,Int}}()
    sizehint!(S, k_eff)

    # Main greedy loop
    for it in 1:k_eff
        best_e = (0, 0)
        best_gain = -Inf

        for e in C
            i, j = e
            b = be_vector(n, v, i, j)

            tmp = Lv_inv * b
            denom = 1.0 + dot(b, tmp)
            numer = dot(tmp, tmp)

            gain = numer / denom
            if gain > best_gain
                best_gain = gain
                best_e = e
            end
        end

        push!(S, best_e)
        delete!(C, best_e)

        i, j = best_e
        b = be_vector(n, v, i, j)
        tmp = Lv_inv * b
        denom = 1.0 + dot(b, tmp)

        Lv_inv .-= (tmp * tmp') ./ denom

        add_edge_mygraph!(g_work, i, j)

        println("Iteration $it / $k_eff: add edge ($i, $j), marginal gain = $best_gain")

        # ---- log every 5 edges ----
        if it % 5 == 0
            open(logfile, "a") do io
                println(io,
                    alg_name, ", n=", n,
                    ", elapsed=", time() - t1,
                    ", added=", it,
                    ", C_info=", information_centrality(g_work, v;
                                                      n_exact_threshold=n_exact_threshold,
                                                      nsamples=nsamples,
                                                      rng=rng)
                )
            end
        end
        # --------------------------
    end

    t2 = time()

    println("=== NaiveGreedy (log) end ===")
    println("=== Running Time : $(t2-t1) ===")

    C1 = information_centrality(g_work, v;
                               n_exact_threshold=n_exact_threshold,
                               nsamples=nsamples,
                               rng=rng)

    # ---- final log ----
    open(logfile, "a") do io
        println(io,
            alg_name, ", n=", n,
            ", elapsed=", time() - t1,
            ", added=", length(S),
            ", C_info=", C1
        )
    end
    # -------------------

    println("Selected edges S (size = $(length(S))):")
    println(S)

    ΔC = C1 - C0
    rel_ΔC = ΔC / (abs(C0) + eps(Float64))

    println("")
    println("Information centrality optimization summary:")
    println("  initial C_info(v) = ", C0)
    println("  final   C_info(v) = ", C1)
    println("  absolute improvement = ", ΔC)
    println("  relative improvement = ", rel_ΔC)
    println("  running time = ", t2 - t1)
    println("")

    return g_work, S, C0, C1
end

function naive_greedy_info_centrality_local_log(g::MyGraph, v::Int;
                                               k::Int=10,
                                               n_exact_threshold::Int=20_000,
                                               nsamples::Int=60,
                                               rng::AbstractRNG=Random.default_rng())

    n = g.n
    @assert 1 <= v <= n "v must be in 1..n"
    @assert k >= 1 "k must be >= 1"

    g_work = copy_mygraph(g)
    t1 = time()

    # ---------- logging config ----------
    logfile  = "info_centrality_logs.txt"
    alg_name = "NaiveGreedyLocal_log"
    # -----------------------------------

    println("=== NaiveGreedyLocal (log) start ===")

    C0 = information_centrality(g_work, v;
                               n_exact_threshold=n_exact_threshold,
                               nsamples=nsamples,
                               rng=rng)

    # ---- log k = 0 ----
    open(logfile, "a") do io
        println(io,
            alg_name, ", n=", n,
            ", elapsed=", time() - t1,
            ", added=0",
            ", C_info=", C0
        )
    end
    # -------------------

    # ------------------------------------------------------------
    # Build LOCAL candidate set: edges incident to v
    # ------------------------------------------------------------
    C = Set{Tuple{Int,Int}}()
    for u in 1:n
        if u == v
            continue
        end
        e = u < v ? (u, v) : (v, u)
        if !(e in g_work.edge)
            push!(C, e)
        end
    end

    println("  number of LOCAL candidate edges |C| = ", length(C))

    k_eff = min(k, length(C))
    if k_eff < k
        println("Warning: requested k = $k but only $(length(C)) local candidate edges available. Using k = $k_eff.")
    end

    if k_eff == 0
        println("No local candidate edges available. Nothing to optimize.")

        open(logfile, "a") do io
            println(io,
                alg_name, ", n=", n,
                ", elapsed=", time() - t1,
                ", added=0",
                ", C_info=", C0
            )
        end

        t2 = time()
        println("=== NaiveGreedyLocal end ===")
        println("=== Running Time : $(t2 - t1) ===")
        return g_work, Tuple{Int,Int}[], C0, C0
    end

    # Grounded Laplacian inverse (dense)
    Lv = grounded_laplacian_dense(g_work, v)
    Lv_inv = inv(Lv)

    println("Matrix Inversion Done.")

    S = Vector{Tuple{Int,Int}}()
    sizehint!(S, k_eff)

    # ------------------------------------------------------------
    # Main greedy loop
    # ------------------------------------------------------------
    for it in 1:k_eff
        best_e = (0, 0)
        best_gain = -Inf

        for e in C
            i, j = e
            b = be_vector(n, v, i, j)

            tmp = Lv_inv * b
            denom = 1.0 + dot(b, tmp)
            numer = dot(tmp, tmp)
            gain = numer / denom

            if gain > best_gain
                best_gain = gain
                best_e = e
            end
        end

        push!(S, best_e)
        delete!(C, best_e)

        i, j = best_e
        b = be_vector(n, v, i, j)
        tmp = Lv_inv * b
        denom = 1.0 + dot(b, tmp)

        Lv_inv .-= (tmp * tmp') ./ denom
        add_edge_mygraph!(g_work, i, j)

        println("Iteration $it / $k_eff: add edge ($i, $j), marginal gain = $best_gain")

        # ---- log every 5 edges ----
        if it % 5 == 0
            Ccur = information_centrality(g_work, v;
                                          n_exact_threshold=n_exact_threshold,
                                          nsamples=nsamples,
                                          rng=rng)
            open(logfile, "a") do io
                println(io,
                    alg_name, ", n=", n,
                    ", elapsed=", time() - t1,
                    ", added=", it,
                    ", C_info=", Ccur
                )
            end
        end
        # --------------------------
    end

    t2 = time()

    println("=== NaiveGreedyLocal (log) end ===")
    println("=== Running Time : $(t2 - t1) ===")

    C1 = information_centrality(g_work, v;
                               n_exact_threshold=n_exact_threshold,
                               nsamples=nsamples,
                               rng=rng)

    # ---- final log ----
    open(logfile, "a") do io
        println(io,
            alg_name, ", n=", n,
            ", elapsed=", time() - t1,
            ", added=", length(S),
            ", C_info=", C1
        )
    end
    # -------------------

    println("Selected edges S (size = $(length(S))):")
    println(S)

    ΔC = C1 - C0
    rel_ΔC = ΔC / (abs(C0) + eps(Float64))

    println("")
    println("Information centrality optimization summary (local):")
    println("  initial C_info(v) = ", C0)
    println("  final   C_info(v) = ", C1)
    println("  absolute improvement = ", ΔC)
    println("  relative improvement = ", rel_ΔC)
    println("  running time = ", t2 - t1)
    println("")

    return g_work, S, C0, C1
end

function gradient_greedy_info_centrality_log(g::MyGraph, v::Int;
                                            k::Int=50,
                                            ε::Float64=0.5,
                                            Kconv::Int=150,
                                            solver_maxits::Int=100,
                                            force_JL::Bool=true,
                                            rng::AbstractRNG=Random.default_rng())

    n = g.n
    @assert 1 <= v <= n
    @assert k >= 1

    t_total_start = time()

    g_work = copy_mygraph(g)

    # ---------- logging config ----------
    logfile = "info_centrality_logs.txt"
    alg_name = "GradientGreedy_log"
    # ------------------------------------

    println("=== GradientGreedy (MT solver, log) start ===")
    C0 = information_centrality(g_work, v; rng=rng)

    # ---- log k = 0 ----
    open(logfile, "a") do io
        println(io,
            alg_name, ", n=", n,
            ", elapsed=", time() - t_total_start,
            ", added=0",
            ", C_info=", C0
        )
    end
    # -------------------

    μ = ε / 12.0
    β = ε / 7.0
    t = Int(ceil(24 * log(n) / (β^2)))
    δ = (β * sqrt(2 * (1 - β))) / (6 * n * (n - 1)^(3/2) * sqrt(1 + β))

    # Build grounded Laplacian once from the current graph (will be updated)
    Lv = grounded_laplacian(g_work, v)
    Lv = SparseMatrixCSC{Float64,Int}(Lv)
    nv = n - 1

    # Decide whether to use JL
    use_JL = force_JL || (t < nv)

    println("Params: ε=$ε, μ=$μ, β=$β, t=$t, δ=$δ, Kconv=$Kconv, threads=$(Threads.nthreads())")
    println("JL mode: ", use_JL ? "ON" : "OFF", force_JL ? " (forced)" : "")

    # ---- parameter capping (engineering-safe) ----
    tmax_hard = 1024          # hard JL cap
    δmin      = 1e-3          # minimum solver tolerance
    budgetGB  = 15.0          # memory budget for Float64 matrices

    # memory-based t cap: one n×t Float64 matrix
    tmax_mem = Int(floor(budgetGB * 1e9 / (8.0 * n)))

    # apply caps
    δ = max(δ, δmin)
    t = min(t, tmax_hard, tmax_mem)

    println("t capped by: theory / hard / memory = ",
            "$(t), hard=$tmax_hard, mem=$tmax_mem")
    # ---------------------------------------------

    # Reusable thread-local RHS buffers (nv is fixed)
    qbufs = [Vector{Float64}(undef, nv) for _ in 1:Threads.nthreads()]

    S = Set{Tuple{Int,Int}}()

    for it in 1:k
        println("\n-- Iteration $it / $k --")

        t_proj_start = time()

        local P::Matrix{Float64}
        local t_used::Int

        if !use_JL
            Lv_dense = Matrix(Lv)
            Lv_inv = inv(Lv_dense)
            t_used = nv

            P = Matrix{Float64}(undef, n, t_used)
            @inbounds for i in 1:nv
                P[i, :] = @view Lv_inv[i, :]
            end
            P[n, :] .= 0.0

        else
            t_used = t
            inv_sqrt_t = 1.0 / sqrt(t_used)

            P = Matrix{Float64}(undef, n, t_used)
            P[n, :] .= 0.0

            f = Laplacians.approxchol_sddm(Lv; tol=δ, verbose=false)

            base_seed = rand(rng, UInt)

            prog = Progress(t_used; desc="JL solves", showspeed=true)
            counter = Atomic{Int}(0)

            @threads for j in 1:t_used
                tid = threadid()
                q = qbufs[tid]

                rj = MersenneTwister(reinterpret(Int, base_seed) + j)
                rademacher_vec!(q, inv_sqrt_t, rj)

                z = f(q)

                @inbounds P[1:nv, j] = z

                cnt = atomic_add!(counter, 1)
                if tid == 1
                    ProgressMeter.update!(prog, cnt)
                end
            end
            ProgressMeter.finish!(prog)
        end

        println("")
        t_proj_end = time()
        println("  [Time] Projection/Embedding = $(t_proj_end - t_proj_start) seconds",
                (!use_JL ? " (no JL, used Lv^{-1})" : " (JL, MT solves, t=$t_used)"))

        # ApproxConv
        t_conv_start = time()
        X = approxconv_fixedK(P, Kconv; rng=rng)
        #X = approxconv_fixedK_bb(P, Kconv)
        #X = union(X1, X2)

        # println(X)
        if !(n in X)
            println("Key Point Missing!")
            push!(X, n)
        end
        t_conv_end = time()
        println("  [Time] ApproxConv = $(t_conv_end - t_conv_start) seconds, |X| = $(length(X))")

        # Farthest valid pair
        t_far_start = time()
        e, d2 = choose_farthest_valid_edge(P, X, g_work.edge, S, n, v)
        t_far_end = time()
        println("  [Time] Farthest-pair search = $(t_far_end - t_far_start) seconds")

        if e === nothing
            println("No valid edge found among convex-hull candidates. Stop early.")
            break
        end

        i, j = e
        println("Selected edge = ($i, $j), embedding distance^2 = $d2")

        push!(S, e)
        add_edge_mygraph!(g_work, i, j)
        add_edge_to_grounded_laplacian!(Lv, n, v, i, j)

        # ---- log every 5 added edges ----
        if it % 5 == 0
            open(logfile, "a") do io
                println(io,
                    alg_name, ", n=", n,
                    ", elapsed=", time() - t_total_start,
                    ", added=", it,
                    ", C_info=", information_centrality(g_work, v; rng=rng)
                )
            end
        end
        # --------------------------------
    end

    println("\n=== GradientGreedy (MT solver, log) end ===")
    C1 = information_centrality(g_work, v; rng=rng)

    ΔC = C1 - C0
    rel_ΔC = ΔC / (abs(C0) + eps(Float64))

    t_total_end = time()

    println("")
    println("Information centrality optimization summary (GradientGreedy MT, log):")
    println("  initial C_info(v) = ", C0)
    println("  final   C_info(v) = ", C1)
    println("  absolute improvement = ", ΔC)
    println("  relative improvement = ", rel_ΔC)
    println("  |S| = ", length(S))
    println("  total running time = ", t_total_end - t_total_start, " seconds")
    println("")

    # ---- final log (always append once) ----
    open(logfile, "a") do io
        println(io,
            alg_name, ", n=", n,
            ", elapsed=", time() - t_total_start,
            ", added=", length(S),
            ", C_info=", C1
        )
    end
    # ---------------------------------------

    return g_work, collect(S), C0, C1
end

function fast_gradient_info_centrality_log(g::MyGraph, v::Int;
                                          k::Int=50,
                                          ε::Float64=0.5,
                                          Kconv::Int=150,
                                          solver_maxits::Int=100,
                                          force_JL::Bool=true,
                                          rng::AbstractRNG=Random.default_rng())

    n = g.n
    @assert 1 <= v <= n
    @assert k >= 1

    t_total_start = time()
    g_work = copy_mygraph(g)

    # ---------- logging config ----------
    logfile = "info_centrality_logs.txt"
    alg_name = "FastGradient_log"
    # ------------------------------------

    println("=== FastGradient (MT, log) start ===")
    C0 = information_centrality(g_work, v; rng=rng)

    # ---- log k = 0 ----
    open(logfile, "a") do io
        println(io,
            alg_name, ", n=", n,
            ", elapsed=", time() - t_total_start,
            ", added=0",
            ", C_info=", C0
        )
    end
    # ------------------

    μ = ε / 12.0
    β = ε / 7.0
    t = Int(ceil(24 * log(n) / (β^2)))
    δ = (β * sqrt(2 * (1 - β))) / (6 * n * (n - 1)^(3/2) * sqrt(1 + β))

    Lv = grounded_laplacian(g_work, v)
    Lv = SparseMatrixCSC{Float64,Int}(Lv)
    nv = n - 1

    use_JL = force_JL || (t < nv)

    println("Params: ε=$ε, β=$β, t=$t, δ=$δ, Kconv=$Kconv, threads=$(Threads.nthreads())")
    println("JL mode: ", use_JL ? "ON" : "OFF")

    # ---- parameter capping ----
    tmax = 1024
    δmin = 1e-3
    δ = max(δ, δmin)
    t = min(t, tmax)
    # --------------------------

    # ---------- initialization (same as old) ----------
    local P::Matrix{Float64}
    local Lv_inv::Matrix{Float64}
    Lv_inv = Matrix{Float64}(undef, 0, 0)

    Qbits = Matrix{Int8}(undef, 0, 0)
    inv_sqrt_t = 0.0

    if !use_JL
        Lv_dense = Matrix(Lv)
        Lv_inv = inv(Lv_dense)

        P = Matrix{Float64}(undef, n, nv)
        @inbounds for i in 1:nv
            P[i, :] = @view Lv_inv[i, :]
        end
        P[n, :] .= 0.0
    else
        inv_sqrt_t = 1.0 / sqrt(t)
        Qbits = rand(Int8[-1, 1], t, nv)

        f_init = Laplacians.approxchol_sddm(Lv; tol=δ, verbose=false)

        qbufs = [Vector{Float64}(undef, nv) for _ in 1:Threads.nthreads()]
        P = Matrix{Float64}(undef, n, t)
        P[n, :] .= 0.0

        @threads for j in 1:t
            q = qbufs[threadid()]
            @inbounds for i in 1:nv
                q[i] = inv_sqrt_t * float(Qbits[j, i])
            end
            z = f_init(q)
            @inbounds P[1:nv, j] = z
        end
    end
    # ------------------------------------

    # convex hull points (same as old)
    X = approxconv_fixedK(P, Kconv; rng=rng)

    # =======================
    # P pruning AFTER X found
    # =======================
    K = length(X)
    d = size(P, 2)

    # position map: node/point id -> row index in Psmall (0 if not in X)
    pos = zeros(Int, n)
    @inbounds for ii in 1:K
        pos[X[ii]] = ii
    end

    # Psmall stores ONLY rows for X, in the same order as X
    Psmall = Matrix{Float64}(undef, K, d)
    @inbounds for ii in 1:K
        r = X[ii]
        Psmall[ii, :] = @view P[r, :]
    end

    # free full P
    P = Matrix{Float64}(undef, 0, 0)
    GC.gc()

    # buffers (same role as old)
    Qy = Vector{Float64}(undef, use_JL ? t : 0)
    S  = Set{Tuple{Int,Int}}()

    println("Main Loop Entered.")

    for it in 1:k
        # ------------------------------------------------------------
        # choose_farthest_valid_edge logic (inlined) using Psmall+X
        # ------------------------------------------------------------
        best_d2 = -Inf
        best_x  = 0
        best_y  = 0

        @inbounds for a in 1:K-1
            xa = X[a]
            pa = @view Psmall[a, :]
            for b in a+1:K
                xb = X[b]
                pb = @view Psmall[b, :]

                # squared distance
                d2 = sum((pa .- pb) .^ 2)

                # map point -> node (same as your choose_farthest_valid_edge)
                i = point_to_node(xa, n, v)
                j = point_to_node(xb, n, v)
                if i == j
                    continue
                end
                e = i < j ? (i, j) : (j, i)

                # must be missing and not selected
                if !(e in g_work.edge) && !(e in S)
                    if d2 > best_d2
                        best_d2 = d2
                        best_x  = xa
                        best_y  = xb
                    end
                end
            end
        end

        if best_x == 0
            break
        end

        i = point_to_node(best_x, n, v)
        j = point_to_node(best_y, n, v)
        e = i < j ? (i, j) : (j, i)

        push!(S, e)
        add_edge_mygraph!(g_work, i, j)

        b = be_vector(n, v, i, j)

        if !use_JL
            y = Lv_inv * b
            denom = 1.0 + dot(b, y)

            @inbounds for r in X
                r == n && continue
                ridx = pos[r]
                ridx == 0 && continue
                Psmall[ridx, :] .-= (y[r] / denom) .* y
            end

            # keep grounded point zero if it exists in X
            if pos[n] != 0
                Psmall[pos[n], :] .= 0.0
            end

            Lv_inv .-= (y * y') ./ denom

        else
            f = Laplacians.approxchol_sddm(Lv; tol=δ, verbose=false)
            y = f(b)
            denom = 1.0 + dot(b, y)

            @threads for jj in 1:t
                s = 0.0
                @inbounds for ii in 1:nv
                    s += float(Qbits[jj, ii]) * y[ii]
                end
                Qy[jj] = inv_sqrt_t * s
            end

            @inbounds for r in X
                r == n && continue
                ridx = pos[r]
                ridx == 0 && continue
                Psmall[ridx, :] .-= (y[r] / denom) .* Qy
            end

            if pos[n] != 0
                Psmall[pos[n], :] .= 0.0
            end
        end

        add_edge_to_grounded_laplacian!(Lv, n, v, i, j)

        # ---- log every 5 edges ----
        if it % 5 == 0
            open(logfile, "a") do io
                println(io,
                    alg_name, ", n=", n,
                    ", elapsed=", time() - t_total_start,
                    ", added=", it,
                    ", C_info=", information_centrality(g_work, v; rng=rng)
                )
            end
        end
        # --------------------------
    end

    C1 = information_centrality(g_work, v; rng=rng)

    # ---- final log ----
    open(logfile, "a") do io
        println(io,
            alg_name, ", n=", n,
            ", elapsed=", time() - t_total_start,
            ", added=", length(S),
            ", C_info=", C1
        )
    end
    # -------------------

    return g_work, collect(S), C0, C1
end



#n = 198  
#n = 453  
#n = 1773
#n = 2029

#n = 4941
#n = 12008
#n = 317080
#n = 1379917




k = 50


filename = "./network/"*string(n)*".txt" 
g = read_graph_relabel(filename)
imax, dmax = max_degree_node(g)
#infocentral = information_centrality(g,imax)
#naive_greedy_info_centrality_log(g,imax,k=k)

g1, S1, C10, C11 = naive_greedy_info_centrality_local_log(g,imax,k=k)

g2, S2, C20, C21 = gradient_greedy_info_centrality_log(g, imax; k=k, Kconv=100,ε=0.2)

g3, S3, C30, C31 =fast_gradient_info_centrality_log(g, imax; k=k, Kconv=100, ε=0.2)


#println(S1)
#println(S2)
#println(S3)
#println("C11 = $(C11-C10), C21=$(C21-C20), Loss = $( ((C11-C10) - (C21-C20)) / (C11-C10))")
#println("C21 = $(C21-C20), C31=$(C31-C30), Loss = $( ((C21-C20) - (C31-C30)) / (C21-C20))")