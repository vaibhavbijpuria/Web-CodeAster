#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

struct PartitionMetrics {
    double load_balance{0.0};
    double max_imbalance_ratio{0.0};
    std::size_t interface_nodes{0};
    std::size_t interface_element_pairs{0};
    double estimated_comm_volume{0.0};
};

class MeshPartitioner {
public:
    MeshPartitioner() = default;

    void setNumPartitions(int p) {
        if (p < 1) {
            p = 1;
        }
        num_partitions_ = p;
    }
    int numPartitions() const { return num_partitions_; }

    void setNumGpus(int g) {
        if (g < 1) {
            g = 1;
        }
        num_gpus_ = g;
    }
    int numGpus() const { return num_gpus_; }

    void buildAdjacency(const std::vector<std::uint32_t>& elem_offsets, const std::vector<std::int32_t>& connectivity);

    std::vector<int> partitionRecursiveCoordinateBisection(const std::vector<double>& node_xyz,
                                                            std::size_t num_nodes);

    std::vector<int> partitionGraphBalanced(std::size_t num_elements);

    void detectInterfaceNodes(const std::vector<int>& elem_part, const std::vector<std::uint32_t>& elem_offsets,
                              const std::vector<std::int32_t>& connectivity, std::vector<std::uint8_t>& node_on_interface,
                              std::vector<std::pair<std::uint32_t, std::uint32_t>>& element_adjacent_parts) const;

    PartitionMetrics computeMetrics(const std::vector<int>& elem_part, std::size_t num_elements,
                                    const std::vector<std::uint8_t>& node_interface_mask,
                                    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& iface_pairs) const;

    void renumberWithinPartitions(std::vector<int>& elem_part, std::vector<std::uint32_t>& elem_offsets,
                                  std::vector<std::int32_t>& connectivity, std::vector<double>& node_xyz,
                                  std::size_t nodes_per_elem);

    std::vector<int> partitionForMultiGpu(const std::vector<double>& node_xyz, std::size_t num_nodes,
                                          std::size_t num_elements);

    std::vector<int> elementPartition() const { return element_partition_; }

private:
    static double bboxLongestAxis(const std::vector<double>& node_xyz, std::size_t num_nodes, int& axis_out);

    void rcbSplit(std::vector<int>& elem_ids, const std::vector<double>& elem_centroids, int part_lo, int part_hi,
                  std::vector<int>& elem_part);

    int num_partitions_{1};
    int num_gpus_{1};
    std::vector<std::vector<std::uint32_t>> adjacency_;
    std::vector<std::uint32_t> elem_offsets_;
    std::vector<std::int32_t> connectivity_;
    std::vector<double> node_xyz_;
    std::vector<int> element_partition_;
};

} // namespace webaster::gpu
