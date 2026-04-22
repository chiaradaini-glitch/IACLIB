#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

using namespace std;

// Function to convert matrix to vector
vector<double> matrixToVector(const vector<vector<double>>& matrix) {
    vector<double> vec;
    for (const auto& row : matrix) {
        vec.insert(vec.end(), row.begin(), row.end());
    }
    return vec;
}

int main() {
    string inputFileName = "weights.csv";
    string outputFileName = "weights_lin.csv";

    // Read matrix from input file
    vector<vector<double>> matrix;
    ifstream inputFile(inputFileName);
    if (!inputFile.is_open()) {
        cerr << "Error: Unable to open input file: " << inputFileName << endl;
        return 1;
    }

    string line;
    while (getline(inputFile, line)) {
        stringstream ss(line);
        vector<double> row;
        double value;
        while (ss >> value) {
            row.push_back(value);
            if (ss.peek() == ',')
                ss.ignore();
        }
        matrix.push_back(row);
    }
    inputFile.close();

    // Convert matrix to vector
    vector<double> vec = matrixToVector(matrix);

    // Write vector to output CSV file
    ofstream outputFile(outputFileName);
    if (!outputFile.is_open()) {
        cerr << "Error: Unable to open output file: " << outputFileName << endl;
        return 1;
    }

    for (size_t i = 0; i < vec.size(); ++i) {
        outputFile << vec[i];
        if (i != vec.size() - 1)
            outputFile << ",";
    }
    outputFile.close();

    cout << "Vector has been written to: " << outputFileName << endl;

    return 0;
}
