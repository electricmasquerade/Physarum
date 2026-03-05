#[compute]
#version 450

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, r32f) uniform readonly image2D trail_read;
layout(set = 0, binding = 1, r32f) uniform writeonly image2D trail_write;

layout(push_constant, std430) uniform PushConstants {
    float decay_rate;
    float diffuse_rate;
    int width;
    int height;
};

void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (pos.x >= width || pos.y >= height) return;
    
    // 3x3 box blur
    float total = 0.0;
    for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
            // wrap neighbors
            ivec2 sample_pos = ivec2(
                (pos.x + dx + width) % width,
                (pos.y + dy + height) % height
            );
            total += imageLoad(trail_read, sample_pos).r;
        }
    }
    
    float diffused = total / 9.0;
    
    // blend between original and blurred based on diffuse_rate
    float original = imageLoad(trail_read, pos).r;
    float result = mix(original, diffused, diffuse_rate);
    
    // apply decay
    result *= (1.0 - decay_rate);
    
    imageStore(trail_write, pos, vec4(result, 0, 0, 0));
}