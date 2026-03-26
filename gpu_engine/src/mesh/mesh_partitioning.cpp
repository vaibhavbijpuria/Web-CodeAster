#include "mesh_partitioning.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace webaster::gpu {

void MeshPartitioner::buildAdjacency(const std::vector<std::uint32_t>& elem_offsets,
                                     const std::vector<std::int32_t>& connectivity) {
    if (elem_offsets.size() < 2) {
        adjacency_.clear();
        elem_offsets_.clear();
        connectivity_.clear();
        return;
    }
    std::size_t nElem = elem_offsets.size() - 1;
    adjacency_.assign(nElem, {});
    auto nodes_of = [&](std::uint32_t e) {
        std::vector<std::int32_t> nd;
        std::uint32_t a = elem_offsets[e];
        std::uint32_t b = elem_offsets[e + 1];
        for (std::uint32_t k = a; k < b; ++k) {
            nd.push_back(connectivity[k]);
        }
        return nd;
    };
    for (std::uint32_t e1 = 0; e1 < nElem; ++e1) {
        auto n1 = nodes_of(e1);
        std::sort(n1.begin(), n1.end());
        for (std::uint32_t e2 = e1 + 1; e2 < nElem; ++e2) {
            auto n2 = nodes_of(e2);
            std::sort(n2.begin(), n2.end());
            std::vector<std::int32_t> inter;
            std::set_intersection(n1.begin(), n1.end(), n2.begin(), n2.end(), std::back_inserter(inter));
            if (inter.size() >= 2) {
                adjacency_[e1].push_back(e2);
                adjacency_[e2].push_back(e1);
            }
        }
    }
    elem_offsets_ = elem_offsets;
    connectivity_ = connectivity;
}

double MeshPartitioner::bboxLongestAxis(const std::vector<double>& node_xyz, std::size_t num_nodes, int& axis_out) {
    if (num_nodes == 0) {
        axis_out = 0;
        return 0.0;
    }
    double minc[3] = {1e300, 1e300, 1e300};
    double maxc[3] = {-1e300, -1e300, -1e300};
    for (std::size_t n = 0; n < num_nodes; ++n) {
        for (int d = 0; d < 3; ++d) {
            double v = node_xyz[n * 3 + d];
            minc[d] = std::min(minc[d], v);
            maxc[d] = std::max(maxc[d], v);
        }
    }
    double span[3] = {maxc[0] - minc[0], maxc[1] - minc[1], maxc[2] - minc[2]};
    axis_out = 0;
    if (span[1] >= span[0] && span[1] >= span[2]) {
        axis_out = 1;
    }
    if (span[2] >= span[0] && span[2] >= span[1]) {
        axis_out = 2;
    }
    return span[axis_out];
}

#include <iterator>

void MeshPartitioner::rcbRecursive(std::vector<int>& elem_ids, const std::vector<double>& elem_centroids, int depth,
                                   std::vector<int>& elem_part) const {
    if (elem_ids.empty()) {
        return;
    }
    int target_parts = 1;
    int d = 0;
    while (target_parts < num_partitions_ && d < depth) {
        target_parts <<= 1;
        ++d;
    }
    if (elem_ids.size() == 1 || depth <= 0) {
        int pid = std::min(depth, num_partitions_ - 1);
        for (int id : elem_ids) {
            elem_part[static_cast<std::size_t>(id)] = pid % num_partitions_;
        }
        return;
    }
    int axis = 0;
    double minc[3] = {1e300, 1e300, 1e300};
    double maxc[3] = {-1e300, -1e300, -1e300};
    for (int eid : elem_ids) {
        std::size_t u = static_cast<std::size_t>(eid);
        for (int k = 0; k < 3; ++k) {
            double v = elem_centroids[u * 3 + k];
            minc[k] = std::min(minc[k], v);
            maxc[k] = std::max(maxc[k], v);
        }
    }
    double span[3] = {maxc[0] - minc[0], maxc[1] - minc[1], maxc[2] - minc[2]};
    axis = 0;
    if (span[1] >= span[0] && span[1] >= span[2]) {
        axis = 1;
    }
    if (span[2] >= span[0] && span[2] >= span[1]) {
        axis = 2;
    }
    std::sort(elem_ids.begin(), elem_ids.end(), [&](int a, int b) {
        return elem_centroids[static_cast<std::size_t>(a) * 3 + axis] <
               elem_centroids[static_cast<std::size_t>(b) * 3 + axis];
    });
    std::size_t mid = elem_ids.size() / 2;
    std::vector<int> left(elem_ids.begin(), elem_ids.begin() + static_cast<std::ptrdiff_t>(mid));
    std::vector<int> right(elem_ids.begin() + static_cast<std::ptrdiff_t>(mid), elem_ids.end());
    rcbRecursive(left, elem_centroids, depth - 1, elem_part);
    rcbRecursive(right, elem_centroids, depth - 1, elem_part);
}

std::vector<int> MeshPartitioner::partitionRecursiveCoordinateBisection(const std::vector<double>& node_xyz,
                                                                      std::size_t num_nodes) const {
    (void)node_xyz;
    (void)num_nodes;
    return {};
}

std::vector<int> MeshPartitioner::partitionGraphBalanced(std::size_t num_elements) {
    if (num_elements == 0) {
        return {};
    }
    std::vector<int> part(num_elements, 0);
    if (num_partitions_ <= 1) {
        element_partition_ = part;
        return part;
    }
    std::vector<std::vector<std::uint32_t>> adj = adjacency_;
    if (adj.size() < num_elements) {
        adj.resize(num_elements);
    }
    std::vector<std::uint32_t> order(num_elements);
    std::iota(order.begin(), order.end(), 0);
    std::vector<int> dist(num_elements, -1);
    std::queue<std::uint32_t> q;
    q.push(0);
    dist[0] = 0;
    while (!q.empty()) {
        std::uint32_t u = q.front();
        q.pop();
        for (std::uint32_t v : adj[u]) {
            if (v < num_elements && dist[v] < 0) {
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
    }
    std::sort(order.begin(), order.end(),
              [&](std::uint32_t a, std::uint32_t b) { return dist[a] < dist[b]; });
    int p = num_partitions_;
    for (std::size_t i = 0; i < num_elements; ++i) {
        part[order[i]] = static_cast<int>(i * p / num_elements);
        if (part[order[i]] >= p) {
            part[order[i]] = p - 1;
        }
    }
    element_partition_ = part;
    return part;
}

void MeshPartitioner::detectInterfaceNodes(const std::vector<int>& elem_part, const std::vector<std::uint32_t>& elem_offsets,
                                           const std::vector<std::int32_t>& connectivity,
                                           std::vector<std::uint8_t>& node_on_interface,
                                           std::vector<std::pair<std::uint32_t, std::uint32_t>>& element_adjacent_parts)
    const {
    std::uint32_t max_node = 0;
    for (std::int32_t c : connectivity) {
        if (c >= 0) {
            max_node = std::max(max_node, static_cast<std::uint32_t>(c));
        }
    }
    node_on_interface.assign(static_cast<std::size_t>(max_node) + 1, 0);
    std::vector<int> node_color(static_cast<std::size_t>(max_node) + 1, -1);
    std::size_t nElem = elem_offsets.size() > 0 ? elem_offsets.size() - 1 : 0;
    for (std::uint32_t e = 0; e < nElem; ++e) {
        int pe = elem_part[e];
        std::uint32_t a = elem_offsets[e];
        std::uint32_t b = elem_offsets[e + 1];
        for (std::uint32_t k = a; k < b; ++k) {
            std::uint32_t nid = static_cast<std::uint32_t>(connectivity[k]);
            if (nid >= node_color.size()) {
                continue;
            }
            if (node_color[nid] < 0) {
                node_color[nid] = pe;
            } else if (node_color[nid] != pe) {
                node_on_interface[nid] = 1;
            }
        }
    }
    element_adjacent_parts.clear();
    for (std::uint32_t e1 = 0; e1 < nElem; ++e1) {
        for (std::uint32_t e2 : adjacency_[e1]) {
            if (e1 < e2 && elem_part[e1] != elem_part[e2]) {
                element_adjacent_parts.push_back({e1, e2});
            }
        }
    }
}

PartitionMetrics MeshPartitioner::computeMetrics(const std::vector<int>& elem_part, std::size_t num_elements,
                                                 const std::vector<std::uint8_t>& node_interface_mask,
                                                 const std::vector<std::pair<std::uint32_t, std::uint32_t>>& iface_pairs)
    const {
    PartitionMetrics m;
    if (num_elements == 0 || num_partitions_ < 1) {
        return m;
    }
    std::vector<std::size_t> counts(static_cast<std::size_t>(num_partitions_), 0);
    for (std::size_t e = 0; e < num_elements; ++e) {
        int p = elem_part[e];
        if (p >= 0 && p < num_partitions_) {
            counts[static_cast<std::size_t>(p)]++;
        }
    }
    std::size_t sum = 0;
    std::size_t mx = 0;
    std::size_t mn = num_elements;
    for (std::size_t c : counts) {
        sum += c;
        mx = std::max(mx, c);
        mn = std::min(mn, c);
    }
    double avg = sum > 0 ? static_cast<double>(sum) / static_cast<double>(num_partitions_) : 0.0;
    m.max_imbalance_ratio = (avg > 1e-12) ? (static_cast<double>(mx) / avg) : 1.0;
    m.load_balance = (mx > 0) ? (static_cast<double>(mn) / static_cast<double>(mx)) : 0.0;
    for (std::uint8_t v : node_interface_mask) {
        if (v) {
            m.interface_nodes++;
        }
    }
    m.interface_element_pairs = iface_pairs.size();
    m.estimated_comm_volume = static_cast<double>(m.interface_nodes) + 2.0 * static_cast<double>(iface_pairs.size());
    return m;
}

void MeshPartitioner::renumberWithinPartitions(std::vector<int>& elem_part, std::vector<std::uint32_t>& elem_offsets,
                                               std::vector<std::int32_t>& connectivity, std::vector<double>& node_xyz,
                                               std::size_t nodes_per_elem) {
    (void)node_xyz;
    if (elem_part.empty() || elem_offsets.size() < 2) {
        return;
    }
    std::size_t nElem = elem_offsets.size() - 1;
    std::vector<std::size_t> order(nElem);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return elem_part[a] < elem_part[b]; });
    std::vector<std::uint32_t> new_off;
    new_off.reserve(elem_offsets.size());
    new_off.push_back(0);
    std::vector<std::int32_t> new_conn;
    std::vector<int> new_part(nElem);
    for (std::size_t k = 0; k < nElem; ++k) {
        std::size_t old_e = order[k];
        new_part[k] = elem_part[old_e];
        std::uint32_t a = elem_offsets[old_e];
        std::uint32_t b = elem_offsets[old_e + 1];
        for (std::uint32_t i = a; i < b; ++i) {
            new_conn.push_back(connectivity[i]);
        }
        new_off.push_back(static_cast<std::uint32_t>(new_conn.size()));
    }
    elem_offsets.swap(new_off);
    connectivity.swap(new_conn);
    elem_part.swap(new_part);
    (void)nodes_per_elem;
}

std::vector<int> MeshPartitioner::partitionForMultiGpu(const std::vector<double>& node_xyz, std::size_t num_nodes,
                                                       std::size_t num_elements) {
    (void)node_xyz;
    (void)num_nodes;
    int target = num_partitions_;
    if (num_gpus_ > target) {
        target = num_gpus_;
    }
    std::vector<int> part(num_elements, 0);
    if (num_elements == 0 || target <= 1) {
        return part;
    }
    std::vector<std::uint32_t> order(num_elements);
    std::iota(order.begin(), order.end(), 0);
    std::vector<int> dist(num_elements, -1);
    std::queue<std::uint32_t> q;
    q.push(0);
    dist[0] = 0;
    std::vector<std::vector<std::uint32_t>> adj = adjacency_;
    if (adj.size() < num_elements) {
        adj.resize(num_elements);
    }
    while (!q.empty()) {
        std::uint32_t u = q.front();
        q.pop();
        for (std::uint32_t v : adj[u]) {
            if (v < num_elements && dist[v] < 0) {
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
    }
    std::sort(order.begin(), order.end(),
              [&](std::uint32_t a, std::uint32_t b) { return dist[a] < dist[b]; });
    for (std::size_t i = 0; i < num_elements; ++i) {
        part[order[i]] = static_cast<int>(i * static_cast<std::size_t>(target) / num_elements);
        if (part[order[i]] >= target) {
            part[order[i]] = target - 1;
        }
    }
    return part;
}

} // namespace webaster::gpu
</think>


<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>
StrReplace