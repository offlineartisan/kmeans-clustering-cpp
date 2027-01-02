#include <omp.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

using namespace std;

class Point
{
private:
    int pointId, clusterId;
    int dimensions;
    vector<double> values;

    vector<double> lineToVec(string &line)
    {
        vector<double> values;
        string tmp = "";

        for (int i = 0; i < (int)line.length(); i++)
        {
            if ((48 <= int(line[i]) && int(line[i])  <= 57) || line[i] == '.' || line[i] == '+' || line[i] == '-' || line[i] == 'e')
            {
                tmp += line[i];
            }
            else if (tmp.length() > 0)
            {

                values.push_back(stod(tmp));
                tmp = "";
            }
        }
        if (tmp.length() > 0)
        {
            values.push_back(stod(tmp));
            tmp = "";
        }

        return values;
    }

public:
    Point(int id, string line)
    {
        pointId = id;
        values = lineToVec(line);
        dimensions = values.size();
        clusterId = 0; // Initially not assigned to any cluster
    }

    int getDimensions() const { return dimensions; }

    int getCluster() const { return clusterId; }

    int getID() const { return pointId; }

    void setCluster(int val) { clusterId = val; }

    double getVal(int pos) const { return values[pos]; }

    const vector<double> &getValues() const { return values; }
};

class Cluster
{
private:
    int clusterId;
    vector<double> centroid;
    vector<Point> points;

public:
    Cluster(int clusterId, const Point &centroid)
    {
        this->clusterId = clusterId;
        this->centroid = centroid.getValues();
        this->addPoint(centroid);
    }

    void addPoint(const Point &p)
    {
        points.push_back(p);
        points.back().setCluster(this->clusterId);
    }

    bool removePoint(int pointId)
    {
        int size = points.size();

        for (int i = 0; i < size; i++)
        {
            if (points[i].getID() == pointId)
            {
                points.erase(points.begin() + i);
                return true;
            }
        }
        return false;
    }

    void removeAllPoints() { points.clear(); }

    int getId() const { return clusterId; }

    const Point &getPoint(int pos) const { return points[pos]; }

    int getSize() const { return points.size(); }

    double getCentroidByPos(int pos) const { return centroid[pos]; }

    const vector<double> &getCentroid() const { return centroid; }

    void setCentroidByPos(int pos, double val) { this->centroid[pos] = val; }
};

class KMeans
{
private:
    int K, iters, dimensions, total_points;
    vector<Cluster> clusters;
    string output_dir;

    static double squaredDistance(const double *a, const double *b, int dims)
    {
        double sum = 0.0;
        for (int j = 0; j < dims; j++)
        {
            double diff = a[j] - b[j];
            sum += diff * diff;
        }
        return sum;
    }

    int getNearestClusterId(const Point &point) const
    {
        const double *point_vals = point.getValues().data();
        int NearestClusterId = clusters[0].getId();

        if (dimensions == 1)
        {
            double min_dist = abs(clusters[0].getCentroid()[0] - point_vals[0]);
            for (int i = 1; i < K; i++)
            {
                double dist = abs(clusters[i].getCentroid()[0] - point_vals[0]);
                if (dist < min_dist)
                {
                    min_dist = dist;
                    NearestClusterId = clusters[i].getId();
                }
            }
            return NearestClusterId;
        }

        double min_dist = squaredDistance(clusters[0].getCentroid().data(), point_vals, dimensions);

        for (int i = 1; i < K; i++)
        {
            double dist = squaredDistance(clusters[i].getCentroid().data(), point_vals, dimensions);
            if (dist < min_dist)
            {
                min_dist = dist;
                NearestClusterId = clusters[i].getId();
            }
        }

        return NearestClusterId;
    }

public:
    KMeans(int K, int iterations, string output_dir)
    {
        this->K = K;
        this->iters = iterations;
        this->output_dir = output_dir;
    }

    void run(vector<Point> &all_points)
    {
        total_points = all_points.size();
        dimensions = all_points[0].getDimensions();

        // Initializing Clusters
        vector<int> used_pointIds;

        for (int i = 1; i <= K; i++)
        {
            while (true)
            {
                int index = rand() % total_points;

                if (find(used_pointIds.begin(), used_pointIds.end(), index) ==
                    used_pointIds.end())
                {
                    used_pointIds.push_back(index);
                    all_points[index].setCluster(i);
                    Cluster cluster(i, all_points[index]);
                    clusters.push_back(cluster);
                    break;
                }
            }
        }
        cout << "Clusters initialized = " << clusters.size() << endl
             << endl;

        cout << "Running K-Means Clustering.." << endl;

        vector<double> centroid_sums((size_t)K * dimensions, 0.0);
        vector<int> cluster_counts(K, 0);

        int iter = 1;
        while (true)
        {
            cout << "Iter - " << iter << "/" << iters << endl;
            bool done = true;

            // Add all points to their nearest cluster
            #pragma omp parallel for reduction(&&: done) num_threads(16)
            for (int i = 0; i < total_points; i++)
            {
                int currentClusterId = all_points[i].getCluster();
                int nearestClusterId = getNearestClusterId(all_points[i]);

                if (currentClusterId != nearestClusterId)
                {
                    all_points[i].setCluster(nearestClusterId);
                    done = false;
                }
            }

            // Accumulate per-cluster sums directly without copying Points into clusters
            fill(centroid_sums.begin(), centroid_sums.end(), 0.0);
            fill(cluster_counts.begin(), cluster_counts.end(), 0);

            for (int i = 0; i < total_points; i++)
            {
                int cluster_idx = all_points[i].getCluster() - 1;
                cluster_counts[cluster_idx]++;
                const double *vals = all_points[i].getValues().data();
                double *sums = centroid_sums.data() + (size_t)cluster_idx * dimensions;
                for (int j = 0; j < dimensions; j++)
                {
                    sums[j] += vals[j];
                }
            }

            // Recalculating the center of each cluster
            for (int i = 0; i < K; i++)
            {
                int ClusterSize = cluster_counts[i];
                if (ClusterSize > 0)
                {
                    const double *sums = centroid_sums.data() + (size_t)i * dimensions;
                    for (int j = 0; j < dimensions; j++)
                    {
                        clusters[i].setCentroidByPos(j, sums[j] / ClusterSize);
                    }
                }
            }

            if (done || iter >= iters)
            {
                cout << "Clustering completed in iteration : " << iter << endl
                     << endl;
                break;
            }
            iter++;
        }

        ofstream pointsFile;
        pointsFile.open(output_dir + "/" + to_string(K) + "-points.txt", ios::out);

        for (int i = 0; i < total_points; i++)
        {
            pointsFile << all_points[i].getCluster() << '\n';
        }

        pointsFile.close();

        // Write cluster centers to file
        ofstream outfile;
        outfile.open(output_dir + "/" + to_string(K) + "-clusters.txt");
        if (outfile.is_open())
        {
            for (int i = 0; i < K; i++)
            {
                cout << "Cluster " << clusters[i].getId() << " centroid : ";
                for (int j = 0; j < dimensions; j++)
                {
                    cout << clusters[i].getCentroidByPos(j) << " ";    // Output to console
                    outfile << clusters[i].getCentroidByPos(j) << " "; // Output to file
                }
                cout << endl;
                outfile << endl;
            }
            outfile.close();
        }
        else
        {
            cout << "Error: Unable to write to clusters.txt";
        }
    }
};

int main(int argc, char **argv)
{
    // Need 3 arguments (except filename) to run, else exit
    if (argc != 4)
    {
        cout << "Error: command-line argument count mismatch. \n ./kmeans <INPUT> <K> <OUT-DIR>" << endl;
        return 1;
    }

    string output_dir = argv[3];

    // Fetching number of clusters
    int K = atoi(argv[2]);

    // Open file for fetching points
    string filename = argv[1];
    ifstream infile(filename.c_str());

    if (!infile.is_open())
    {
        cout << "Error: Failed to open file." << endl;
        return 1;
    }

    // Fetching points from file
    int pointId = 1;
    vector<Point> all_points;
    string line;

    while (getline(infile, line))
    {
        Point point(pointId, line);
        all_points.push_back(point);
        pointId++;
    }
    
    infile.close();
    cout << "\nData fetched successfully!" << endl
         << endl;

    // Return if number of clusters > number of points
    if ((int)all_points.size() < K)
    {
        cout << "Error: Number of clusters greater than number of points." << endl;
        return 1;
    }

    // Running K-Means Clustering
    int iters = 100;

    KMeans kmeans(K, iters, output_dir);
    kmeans.run(all_points);

    return 0;
}
