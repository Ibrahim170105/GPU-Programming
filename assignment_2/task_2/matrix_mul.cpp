#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
using namespace std;

int main()
{
    string name1 , name2;
    cout<<"Enter file name:";
    cin>>name1;
    cout<<"Enter another file name:";
    cin>>name2;
    ifstream file1(name1);
    ifstream file2(name2);
    if (!file1 || !file2) 
    {
        cerr << "Failed to open input files\n";
        return 1;
    }

    int r1, c1, r2, c2;
    if (!(file1 >> r1 >> c1) || !(file2 >> r2 >> c2)) 
    {
        cerr << "Failed to read matrix dimensions from input files\n";
        return 1;
    }

    if (c1 != r2) 
    {
        cerr << "Incompatible dimensions for matrix multiplication: c1 must equal r2\n";
        return 1;
    }

    vector<vector<int>> arr1(r1, vector<int>(c1));
    vector<vector<int>> arr2(r2, vector<int>(c2));

    for (int i = 0; i < r1; ++i) 
    {
        for (int j = 0; j < c1; ++j) 
        {
            if (!(file1 >> arr1[i][j])) 
            {
                cerr << "Failed to read element for matrix 1\n";
                return 1;
            }
        }
    }

    for (int i = 0; i < r2; ++i) 
    {
        for (int j = 0; j < c2; ++j) 
        {
            if (!(file2 >> arr2[i][j])) 
            {
                cerr << "Failed to read element for matrix 2\n";
                return 1;
            }
        }
    }

    ofstream file3("output.txt");
    if (!file3) 
    {
        cerr << "Failed to open output file\n";
        return 1;
    }

    file3 <<r1<<"\n"<<c2 <<endl;
    vector<vector<long long>> arr3(r1, vector<long long>(c2, 0));

    auto cpu_start = chrono::high_resolution_clock::now();
    for (int i = 0; i < r1; ++i) 
    {
        for (int j = 0; j < c2; ++j) 
        {
            long long sum = 0;
            for (int k = 0; k < c1; ++k) 
            {
                sum += static_cast<long long>(arr1[i][k]) * static_cast<long long>(arr2[k][j]);
            }
            arr3[i][j] = sum;
            file3 << arr3[i][j]<<" ";
        }
        file3 << endl;
    }
    auto cpu_end = chrono::high_resolution_clock::now();
    double cpu_time = chrono::duration<double, milli>(cpu_end - cpu_start).count();

    cout << "Matrix Size: " << r1 << " x " << c2 << endl;
    cout << "CPU Time (ms): " << cpu_time << endl;
    return 0;
}