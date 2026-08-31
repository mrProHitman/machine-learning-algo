//
// Created by tanush on 8/31/26.
//
#include <iostream>
#include <vector>
#include <cmath>
#include <utility>
#include <queue>
// Computes eigenvalues and eigenvectors for a symmetric matrix using the Jacobi Method
std::pair<std::vector<float>, std::vector<std::vector<float>>> jacobi_eigen(std::vector<std::vector<float>> S) {
    int n = S.size();
    
    // Initialize eigenvectors to the identity matrix
    std::vector<std::vector<float>> V(n, std::vector<float>(n, 0.0f));
    for (int i = 0; i < n; i++) V[i][i] = 1.0f;

    int max_iter = 100;
    for (int iter = 0; iter < max_iter; iter++) {
        // 1. Find the largest off-diagonal element
        int p = 0, q = 1;
        float max_val = 0.0f;
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (std::abs(S[i][j]) > max_val) {
                    max_val = std::abs(S[i][j]);
                    p = i; q = j;
                }
            }
        }

        // If the largest off-diagonal is tiny, the matrix is effectively diagonalized
        if (max_val < 1e-6) break; 

        // 2. Calculate the Givens rotation parameters (t, c, s) cleanly without slow trig functions
        float tau = (S[q][q] - S[p][p]) / (2.0f * S[p][q]);
        float t = (tau >= 0) ? 1.0f / (tau + std::sqrt(1.0f + tau * tau)) 
                             : -1.0f / (-tau + std::sqrt(1.0f + tau * tau));
        float c = 1.0f / std::sqrt(1.0f + t * t);
        float s = t * c;

        // 3. Apply the rotation to the Covariance Matrix S
        float Spp = S[p][p];
        float Sqq = S[q][q];
        float Spq = S[p][q];

        S[p][p] = c * c * Spp - 2.0f * s * c * Spq + s * s * Sqq;
        S[q][q] = s * s * Spp + 2.0f * s * c * Spq + c * c * Sqq;
        S[p][q] = S[q][p] = 0.0f;

        for (int i = 0; i < n; i++) {
            if (i != p && i != q) {
                float Sip = S[i][p];
                float Siq = S[i][q];
                S[i][p] = S[p][i] = c * Sip - s * Siq;
                S[i][q] = S[q][i] = s * Sip + c * Siq;
            }
        }

        // 4. Apply the rotation to the Eigenvector Matrix V
        for (int i = 0; i < n; i++) {
            float Vip = V[i][p];
            float Viq = V[i][q];
            V[i][p] = c * Vip - s * Viq;
            V[i][q] = s * Vip + c * Viq;
        }
    }

    // Extract eigenvalues from the diagonal
    std::vector<float> eigenvalues(n);
    for (int i = 0; i < n; i++) {
        eigenvalues[i] = S[i][i];
    }

    return {eigenvalues, V};
}
void matmul(const std::vector<std::vector<float>> &A,const std::vector<std::vector<float>> &B,std::vector<std::vector<float>> &C) {
	if(A[0].size() != B.size()) return;
	for(int i = 0; i < A.size(); i++) {
		for(int j = 0; j < B[0].size(); j++) {
			C[i][j] = 0;
			for(int k = 0; k < A[0].size(); k++) {
				C[i][j] += A[i][k]*B[k][j];
			}
		}
	}
}
std::vector<std::vector<float>> transpose(const std::vector<std::vector<float>> &A) {
if (A.empty()) return {};
    int rows = A.size();
    int cols = A[0].size();
    std::vector<std::vector<float>> A_T(cols, std::vector<float>(rows, 0.0f));
    
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            A_T[j][i] = A[i][j];
        }
    }
    return A_T;
}
static inline float mean(const std::vector<float> &A = {}) {
	float sum {};
	for(auto &i : A) {
		sum+=i;
	}  return sum/A.size();
}
static inline float mean(const std::vector<std::vector<float>> &A = {{}}) {
	float sum {};
	float count {};
	for(auto &i : A) {
		for(auto &j : i) {
			sum+=j;
		}
		count+= i.size();
	}   return sum/count;
}
static inline float std_dev(const std::vector<float> &A) {
if (A.size() < 2) return 0.0f; 
    
    float m = mean(A);
    float sum_sq_diff = 0.0f;
    
    // Numerically stable formulation
    for(auto &i : A) {  
        float diff = i - m;
        sum_sq_diff += diff * diff;
    }
    
    // Using N-1 to match your covariance function
    return std::sqrt(sum_sq_diff / (A.size() - 1));
}
void normal(std::vector<float> &A) {
	float m = mean(A);
	float std_A = std_dev(A);
	for(int i = 0; i < A.size(); i++) {
			A[i] = (A[i] - m)/std_A;
	}
}
float cov(const std::vector<float> &a, const std::vector<float> &b) {
	if(a.size() != b.size()) return 0;
	float mean_a = mean(a);
	float mean_b = mean(b);
	float sum = 0;
	for(int i = 0; i < a.size(); i++) {
		sum += (a[i] - mean_a)*(b[i] - mean_b);
	}  return sum/(a.size()-1);
}
void print(const std::vector<std::vector<float>> &A) {
	for(auto &i : A) {
		for(auto &j : i) {
			std::cout << j << ", ";
		} std::cout << "\n";
	}
}
std::vector<std::vector<float>> PCA(int n, int k,const std::vector<std::vector<float>> &A) {
    if (k >= n) return A;
	std::vector<std::vector<float>> X = A;
	print(X);
	for(int i = 0; i < X.size(); i++) {
		std::cout << mean(X[i]) << ", ";
		std::cout << std_dev(X[i]) << std::endl;
		normal(X[i]);
	}
	std::vector<std::vector<float>> cov_mat;
	cov_mat.reserve(A[0].size());
	for(int i = 0; i < A.size(); i++) {
		cov_mat.push_back({});
		cov_mat[i].reserve(A[0].size());
		for(int j = 0; j < A.size(); j++) {
			cov_mat[i].push_back(cov(X[i], X[j]));
		}
	}
	print(X);
	print(cov_mat);
	auto [eigenvalues, eigenvectors] = jacobi_eigen(cov_mat);
	std::priority_queue<std::pair<float, std::vector<float>>> pq;
	for(int i = 0; i < n; i++) {
        std::vector<float> eigen_col(n);
        for(int j = 0; j < n; j++) {
            eigen_col[j] = eigenvectors[j][i];
        }
		std::cout << "Eigen value << " << eigenvalues[i] << std::endl;
		std::cout << "Eigen vector << " << eigen_col[0] << ", " << eigen_col[1] << ", " << eigen_col[2] << ", " << eigen_col[3] << std::endl;
        pq.push({eigenvalues[i], eigen_col});
    }
	std::vector<std::vector<float>> W_T(k, std::vector<float>(n));
    for(int i = 0; i < k; i++) {
        W_T[i] = pq.top().second; 
        pq.pop();
    }
	std::vector<std::vector<float>> vec(k, std::vector<float>(A[0].size(), 0.0f));
	matmul(W_T, X, vec);
	print(vec);
	return vec;
}
int main(void) {
	std::vector<std::vector<float>> pe{{-1000, 2, 3}, {4, 5, 6}, {7, 8, 89}};
	PCA(pe.size(), 2, pe);
	return 0;
}