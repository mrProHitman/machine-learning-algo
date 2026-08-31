#include <iostream>
#include <vector>
#include <random>
std::pair<float, float> lin_reg(const std::vector<float> &x,const std::vector<float> &y) {
    if(x.size() != y.size()) return {0, 0};
    float x_sqr_sum {};
    float xy_sum {};
    float  x_sum {};
    float y_sum {};
    for(int i = 0; i < x.size(); i++) {
        x_sqr_sum += x[i]*x[i];
        xy_sum += x[i]*y[i];
        x_sum += x[i];
        y_sum += y[i];
    }
    float a = (y_sum*x_sqr_sum - x_sum*xy_sum)/(x.size()*x_sqr_sum - x_sum*x_sum);
    float b = (x.size()*xy_sum - x_sum*y_sum)/(x.size()*x_sqr_sum - x_sum*x_sum);
    return {b, a};
}
int main() {
// Independent variable (X)
    std::vector<float> x {};
    x.reserve(100000000);
    std::vector<float> y {};
    y.reserve(100000000);
    std::random_device rd;

    // 2. Initialize the Mersenne Twister random number engine with the seed
    std::mt19937 gen(rd());

    // 3. Define the distribution range [min, max)
    // In this case, between 0.0 and 10.0
    std::uniform_real_distribution<float> dist(0.0f, 10.0f);
    for(int i = 0; i < 100000000; i++) {
        x.push_back(dist(gen));
        y.push_back(dist(gen));
    }
    // Your linear regression code goes here...
    auto [m, c] = lin_reg(x, y);
    std::cout << "slope = " << m << "\n";
    std::cout << "y-intercept = " << c << "\n";
    return 0;
}